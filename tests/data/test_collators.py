import types

import pytest
import torch
from torch.utils.data import IterableDataset

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.chat_template import add_mtp_labels
from veomni.utils.constants import IGNORE_INDEX
from veomni.utils.device import IS_NPU_AVAILABLE


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _PickleUnsizedIterable(IterableDataset):
    def __iter__(self):
        yield [{"index": 1}]


class _PickleSizedIterable(_PickleUnsizedIterable):
    def __len__(self):
        return 1


class _PickleStatefulUnsizedIterable(_PickleUnsizedIterable):
    def __init__(self):
        self.cursor = 0

    def state_dict(self):
        return {"cursor": self.cursor}

    def load_state_dict(self, state_dict):
        self.cursor = state_dict["cursor"]


class _PickleStatefulSizedIterable(_PickleStatefulUnsizedIterable):
    def __len__(self):
        return 1


def _assert_host_packed_metadata(out, slices):
    assert out["packed_sequence_slices"] == slices
    assert out["attention_mask_is_all_ones"] is True


def _fake_ps(sp_enabled: bool, sp_size: int = 1, sp_rank: int = 0):
    return types.SimpleNamespace(sp_enabled=sp_enabled, sp_size=sp_size, sp_rank=sp_rank)


@pytest.fixture
def features_two_samples():
    # Two samples with different lengths
    f1 = {
        "input_ids": torch.tensor([11, 12, 13], dtype=torch.long),
        "attention_mask": torch.tensor([1, 1, 1], dtype=torch.long),
        "labels": torch.tensor([2], dtype=torch.long),  # sample-level label
    }
    f2 = {
        "input_ids": torch.tensor([21, 22], dtype=torch.long),
        "attention_mask": torch.tensor([1, 1], dtype=torch.long),
        "labels": torch.tensor([1], dtype=torch.long),
    }
    return [f1, f2]


def test_make_micro_batch_collator_splits_partial_final_batch():
    import veomni.data.data_collator as m

    collator = m.MakeMicroBatchCollator(num_micro_batch=2, internal_data_collator=m.NoopDataCollator())

    full_batch = [({"input_ids": torch.tensor([i])},) for i in range(4)]
    assert [len(micro_batch) for micro_batch in collator(full_batch)] == [2, 2]

    partial_batch = [({"input_ids": torch.tensor([i])},) for i in range(3)]
    assert [len(micro_batch) for micro_batch in collator(partial_batch)] == [2, 1]

    undersized_batch = [({"input_ids": torch.tensor([0])},)]
    assert [len(micro_batch) for micro_batch in collator(undersized_batch)] == [1]


def test_fixed_batch_wrappers_skip_empty_transform_results():
    from torch.utils.data import Dataset, IterableDataset

    from veomni.data.dataset import NonEmptyIterableDataset, NonEmptyMappingDataset

    class _Mapping(Dataset):
        def __len__(self):
            return 3

        def __getitem__(self, index):
            return [] if index == 0 else [{"index": index}]

    mapping = NonEmptyMappingDataset(_Mapping())
    assert len(mapping) == 3
    assert mapping[0] == [{"index": 1}]
    assert mapping[1] == [{"index": 1}]
    assert mapping[2] == [{"index": 2}]

    class _EmptyMapping(Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, index):
            return []

    with pytest.raises(ValueError, match="All transformed samples are empty"):
        NonEmptyMappingDataset(_EmptyMapping())[0]

    class _Iterable(IterableDataset):
        def __iter__(self):
            yield []
            yield [{"index": 1}]
            yield []
            yield [{"index": 2}]

    assert list(NonEmptyIterableDataset(_Iterable())) == [[{"index": 1}], [{"index": 2}]]


def test_fixed_batch_iterable_wrapper_preserves_stateful_resume():
    from collections.abc import Sized

    from torch.utils.data import IterableDataset
    from torchdata.stateful_dataloader import Stateful, StatefulDataLoader

    from veomni.data.dataset import NonEmptyIterableDataset

    class _StatefulIterable(IterableDataset):
        def __init__(self):
            self.cursor = 0
            self.load_calls = 0

        def __iter__(self):
            for index in range(self.cursor, 5):
                self.cursor = index + 1
                yield [] if index == 0 else [{"index": index}]

        def __len__(self):
            return 5

        def state_dict(self):
            return {"cursor": self.cursor}

        def load_state_dict(self, state_dict):
            self.load_calls += 1
            self.cursor = state_dict["cursor"]

    dataset = _StatefulIterable()
    wrapped = NonEmptyIterableDataset(dataset)
    assert isinstance(wrapped, Stateful)
    assert isinstance(wrapped, Sized)
    assert len(wrapped) == 5
    loader = StatefulDataLoader(wrapped, batch_size=None, num_workers=0)
    iterator = iter(loader)
    assert next(iterator) == [{"index": 1}]
    state = loader.state_dict()
    assert state["dataset_state"] == {"cursor": 2}

    resumed_dataset = _StatefulIterable()
    resumed_loader = StatefulDataLoader(NonEmptyIterableDataset(resumed_dataset), batch_size=None, num_workers=0)
    resumed_loader.load_state_dict(state)
    resumed_iterator = iter(resumed_loader)
    assert next(resumed_iterator) == [{"index": 2}]
    assert resumed_dataset.load_calls == 1

    class _UnsizedIterable(IterableDataset):
        def __iter__(self):
            yield [{"index": 3}]

    unsized = NonEmptyIterableDataset(_UnsizedIterable())
    assert not isinstance(unsized, Sized)
    assert not hasattr(unsized, "__len__")
    assert list(unsized) == [[{"index": 3}]]

    stateless = NonEmptyIterableDataset(_UnsizedIterable())
    assert not isinstance(stateless, Stateful)
    assert not hasattr(stateless, "state_dict")


def test_fixed_batch_iterable_wrapper_pickle_round_trip():
    import pickle

    from veomni.data.dataset import NonEmptyIterableDataset

    for dataset in (
        _PickleUnsizedIterable(),
        _PickleSizedIterable(),
        _PickleStatefulUnsizedIterable(),
        _PickleStatefulSizedIterable(),
    ):
        wrapped = NonEmptyIterableDataset(dataset)
        restored = pickle.loads(pickle.dumps(wrapped))
        assert type(restored) is type(wrapped)
        assert list(restored) == [[{"index": 1}]]


def test_mtp_labels_pack_on_the_sequence_dim_without_crossing_samples(monkeypatch):
    import veomni.data.data_collator as m

    monkeypatch.setattr(m, "get_parallel_state", lambda: _fake_ps(sp_enabled=False))
    features = [
        {
            "input_ids": torch.tensor([10, 11, 12, 13]),
            "attention_mask": torch.ones(4, dtype=torch.long),
            "labels": torch.tensor([10, 11, 12, 13]),
        },
        {
            "input_ids": torch.tensor([20, 21, 22]),
            "attention_mask": torch.ones(3, dtype=torch.long),
            "labels": torch.tensor([20, 21, 22]),
        },
    ]
    for feature in features:
        add_mtp_labels(feature, num_depths=2)

    collator = m.MainCollator()
    out = collator(features)

    expected = torch.tensor(
        [
            [12, 13, IGNORE_INDEX, IGNORE_INDEX, 22, IGNORE_INDEX, IGNORE_INDEX],
            [13, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX],
        ]
    ).unsqueeze(0)
    assert torch.equal(out["mtp_labels"], expected)


def test_seqcls_collator_sp_disabled(monkeypatch, features_two_samples):
    import veomni.data.data_collator as m

    monkeypatch.setattr(m, "get_parallel_state", lambda: _fake_ps(sp_enabled=False))

    collator = m.MainCollator(seq_classification=True)
    out = collator(features_two_samples)
    exp_input_ids = torch.tensor([[11, 12, 13, 21, 22]], dtype=torch.long)
    exp_attn = torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long)
    exp_pos = torch.tensor([[0, 1, 2, 0, 1]], dtype=torch.long)
    exp_labels = torch.tensor([[2, 1]], dtype=torch.long)
    exp_cu_seq_lens = torch.tensor([0, 3, 5], dtype=torch.int32)
    exp_max_length = 3

    assert torch.equal(out["input_ids"], exp_input_ids)
    assert torch.equal(out["attention_mask"], exp_attn)
    assert torch.equal(out["position_ids"], exp_pos)
    assert torch.equal(out["labels"], exp_labels)
    assert torch.equal(out["cu_seq_lens_q"], exp_cu_seq_lens)
    assert torch.equal(out["cu_seq_lens_k"], exp_cu_seq_lens)
    assert out["max_length_q"] == exp_max_length
    assert out["max_length_k"] == exp_max_length
    _assert_host_packed_metadata(out, ((0, 3), (3, 5)))


def test_seqcls_collator_sp_enabled(monkeypatch, features_two_samples):
    import veomni.data.data_collator as m

    monkeypatch.setattr(m, "get_parallel_state", lambda: _fake_ps(sp_enabled=True))

    collator = m.MainCollator(seq_classification=True)
    out = collator(features_two_samples)
    exp_input_ids = torch.tensor([[11, 12, 13, 21, 22]], dtype=torch.long)
    exp_attn = torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long)
    exp_pos = torch.tensor([[0, 1, 2, 0, 1]], dtype=torch.long)
    exp_labels = torch.tensor([[2, 1]], dtype=torch.long)
    exp_cu_seq_lens = torch.tensor([0, 3, 5], dtype=torch.int32)
    exp_max_length = 3

    assert torch.equal(out["input_ids"], exp_input_ids)
    assert torch.equal(out["attention_mask"], exp_attn)
    assert torch.equal(out["position_ids"], exp_pos)
    assert torch.equal(out["labels"], exp_labels)
    assert torch.equal(out["cu_seq_lens_q"], exp_cu_seq_lens)
    assert torch.equal(out["cu_seq_lens_k"], exp_cu_seq_lens)
    assert out["max_length_q"] == exp_max_length
    assert out["max_length_k"] == exp_max_length
    _assert_host_packed_metadata(out, ((0, 3), (3, 5)))


@pytest.mark.skipif(IS_NPU_AVAILABLE, reason="NPU does not support this padding test yet.")
def test_data_collator_pad_to_length_sp_disabled(monkeypatch, features_two_samples):
    import veomni.data.data_collator as m

    pad_to_length = 8
    monkeypatch.setattr(m, "get_parallel_state", lambda: _fake_ps(sp_enabled=False))
    token_labels = [
        {
            **features_two_samples[0],
            "labels": torch.tensor([2, 3, 4], dtype=torch.long),
        },
        {
            **features_two_samples[1],
            "labels": torch.tensor([1, 2], dtype=torch.long),
        },
    ]
    collator = m.MainCollator(pad_to_length=pad_to_length)
    out = collator(token_labels)

    exp_input_ids = torch.tensor([[11, 12, 13, 21, 22, 0, 0, 0]], dtype=torch.long)
    exp_attn = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
    exp_pos = torch.tensor([[0, 1, 2, 0, 1, 0, 0, 0]], dtype=torch.long)
    exp_labels = torch.tensor([[2, 3, 4, IGNORE_INDEX, 2, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]], dtype=torch.long)
    # pad_to_length tail is coalesced for both FA and linear-attn cu-seqlens.
    exp_cu_seq_lens = torch.tensor([0, 3, 5, 8], dtype=torch.int32)
    exp_max_length = 3

    assert torch.equal(out["input_ids"], exp_input_ids)
    assert torch.equal(out["attention_mask"], exp_attn)
    assert torch.equal(out["position_ids"], exp_pos)
    assert torch.equal(out["labels"], exp_labels)
    assert torch.equal(out["cu_seq_lens_q"], exp_cu_seq_lens)
    assert torch.equal(out["cu_seq_lens_k"], exp_cu_seq_lens)
    assert torch.equal(out["linear_attn_cu_seq_lens_q"], exp_cu_seq_lens)
    assert int(out["tail_padding_length"]) == 3
    assert out["tail_padding_length_host"] == 3
    assert out["max_length_q"] == exp_max_length
    assert out["max_length_k"] == exp_max_length
    _assert_host_packed_metadata(out, ((0, 3), (3, 5), (5, 8)))


def test_seqcls_collator_pad_to_length_sp_enabled(monkeypatch, features_two_samples):
    import veomni.data.data_collator as m

    pad_to_length = 8
    sp_size = 2
    monkeypatch.setattr(m, "get_parallel_state", lambda: _fake_ps(sp_enabled=True, sp_size=sp_size, sp_rank=0))
    token_labels = [
        {
            **features_two_samples[0],
            "labels": torch.tensor([2, 3, 4], dtype=torch.long),
        },
        {
            **features_two_samples[1],
            "labels": torch.tensor([1, 2], dtype=torch.long),
        },
    ]
    collator = m.MainCollator(pad_to_length=pad_to_length)
    out = collator(token_labels)
    # SP slicing; lengths stay at pad_to_length // sp_size.
    # attention mask is not sliced
    exp_input_ids = torch.tensor([[11, 12, 13, 21]], dtype=torch.long)
    exp_attn = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
    exp_pos = torch.tensor([[0, 1, 2, 0]], dtype=torch.long)
    exp_labels = torch.tensor([[3, 4, IGNORE_INDEX, 2]], dtype=torch.long)
    exp_cu_seq_lens = torch.tensor([0, 3, 5, 8], dtype=torch.int32)
    exp_max_length = 3

    assert torch.equal(out["input_ids"], exp_input_ids)
    assert torch.equal(out["attention_mask"], exp_attn)
    assert torch.equal(out["position_ids"], exp_pos)
    assert torch.equal(out["labels"], exp_labels)
    assert torch.equal(out["cu_seq_lens_q"], exp_cu_seq_lens)
    assert torch.equal(out["cu_seq_lens_k"], exp_cu_seq_lens)
    assert torch.equal(out["linear_attn_cu_seq_lens_q"], exp_cu_seq_lens)
    assert int(out["tail_padding_length"]) == 3
    assert out["tail_padding_length_host"] == 3
    assert out["max_length_q"] == exp_max_length
    assert out["max_length_k"] == exp_max_length
    _assert_host_packed_metadata(out, ((0, 3), (3, 5), (5, 8)))

    monkeypatch.setattr(m, "get_parallel_state", lambda: _fake_ps(sp_enabled=True, sp_size=sp_size, sp_rank=1))
    collator = m.MainCollator(pad_to_length=pad_to_length)
    out = collator(token_labels)
    # SP slicing; lengths stay at pad_to_length // sp_size.
    # attention mask is not sliced
    exp_input_ids = torch.tensor([[22, 0, 0, 0]], dtype=torch.long)
    exp_attn = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
    exp_pos = torch.tensor([[1, 0, 0, 0]], dtype=torch.long)
    exp_labels = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]], dtype=torch.long)
    exp_cu_seq_lens = torch.tensor([0, 3, 5, 8], dtype=torch.int32)
    exp_max_length = 3

    assert torch.equal(out["input_ids"], exp_input_ids)
    assert torch.equal(out["attention_mask"], exp_attn)
    assert torch.equal(out["position_ids"], exp_pos)
    assert torch.equal(out["labels"], exp_labels)
    assert torch.equal(out["cu_seq_lens_q"], exp_cu_seq_lens)
    assert torch.equal(out["cu_seq_lens_k"], exp_cu_seq_lens)
    assert torch.equal(out["linear_attn_cu_seq_lens_q"], exp_cu_seq_lens)
    assert int(out["tail_padding_length"]) == 3
    assert out["tail_padding_length_host"] == 3
    assert out["max_length_q"] == exp_max_length
    assert out["max_length_k"] == exp_max_length
    _assert_host_packed_metadata(out, ((0, 3), (3, 5), (5, 8)))


def test_packing_collator_clamps_linear_attn_tail_padding_length(monkeypatch, features_two_samples):
    import veomni.data.data_collator as m

    monkeypatch.setattr(m, "get_parallel_state", lambda: _fake_ps(sp_enabled=True))
    monkeypatch.setattr(m.PackingCollator, "pad_batch_to_length", lambda _, batch: batch)

    token_labels = [
        {
            **features_two_samples[0],
            "labels": torch.tensor([2, 3, 4], dtype=torch.long),
        },
        {
            **features_two_samples[1],
            "labels": torch.tensor([1, 2], dtype=torch.long),
        },
    ]
    collator = m.PackingCollator(pad_to_length=4)

    out = collator(token_labels)

    assert m._LINEAR_ATTN_TAIL_PADDING_LENGTH not in out


@pytest.mark.parametrize(
    ("attention_mask", "expected"),
    [
        (None, True),
        (torch.tensor([[1, 1, 1, 1, 1]]), True),
        (torch.tensor([[1, 1, 0, 1, 1]]), False),
        (torch.ones(1, 5, dtype=torch.long, device="meta"), None),
    ],
)
def test_attention_mask_is_all_ones_only_reports_checked_masks(attention_mask, expected):
    from veomni.data.data_collator import add_flash_attention_kwargs_from_position_ids

    batch = {"position_ids": torch.tensor([[0, 1, 2, 0, 1]])}
    if attention_mask is not None:
        batch["attention_mask"] = attention_mask

    add_flash_attention_kwargs_from_position_ids(batch)

    assert batch["attention_mask_is_all_ones"] is expected


# TODO: add omni data ci test
