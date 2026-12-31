import types

import pytest
import torch
from torch.utils.data import IterableDataset

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.chat_template import add_mtp_labels
from veomni.utils.constants import IGNORE_INDEX
from veomni.utils.device import IS_NPU_AVAILABLE


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _skip_empty_transform(sample, source_name=None):
    value = sample["value"]
    if value % 3 == 0:
        return None
    if value % 3 == 1:
        return []
    return [{"value": value, "source_name": source_name}]


def _unit_length(sample):
    return 1


class _StatefulValueIterable(IterableDataset):
    def __init__(self):
        self.cursor = 0
        self.load_calls = 0

    def __iter__(self):
        for index in range(self.cursor, 6):
            self.cursor = index + 1
            yield {"value": index}

    def __len__(self):
        return 6

    def state_dict(self):
        return {"cursor": self.cursor}

    def load_state_dict(self, state_dict):
        self.load_calls += 1
        self.cursor = state_dict["cursor"]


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


def test_dataset_transform_skips_none_and_empty_results():
    from veomni.data.dataset import (
        EnergonDataset,
        InterleavedIterableDataset,
        InterleavedMappingDataset,
        IterativeDataset,
        MappingDataset,
    )

    data = [{"value": index} for index in range(6)]
    mapping = MappingDataset(data, transform=_skip_empty_transform)
    assert len(mapping) == 6
    assert [mapping[index] for index in range(6)] == [
        [{"value": 2, "source_name": None}],
        [{"value": 2, "source_name": None}],
        [{"value": 2, "source_name": None}],
        [{"value": 5, "source_name": None}],
        [{"value": 5, "source_name": None}],
        [{"value": 5, "source_name": None}],
    ]
    with pytest.raises(ValueError, match="All transformed samples are empty"):
        MappingDataset([{"value": 0}, {"value": 1}], transform=_skip_empty_transform)[0]

    assert list(IterativeDataset(data, transform=_skip_empty_transform)) == [
        [{"value": 2, "source_name": None}],
        [{"value": 5, "source_name": None}],
    ]
    assert list(EnergonDataset(data, transform=_skip_empty_transform)) == [
        [{"value": 2, "source_name": None}],
        [{"value": 5, "source_name": None}],
    ]
    assert list(IterativeDataset([{"value": 0}, {"value": 1}], transform=_skip_empty_transform)) == []

    interleaved_data = [
        {"value": 0, "ds_idx": 0, "source_name": "a"},
        {"value": 1, "ds_idx": 1, "source_name": "b"},
        {"value": 2, "ds_idx": 0, "source_name": "a"},
        {"value": 5, "ds_idx": 1, "source_name": "b"},
    ]
    expected = [
        [{"value": 2, "source_name": "a", "ds_idx": 0}],
        [{"value": 5, "source_name": "b", "ds_idx": 1}],
    ]
    assert list(InterleavedIterableDataset(interleaved_data, transform=_skip_empty_transform)) == expected
    interleaved_mapping = InterleavedMappingDataset(interleaved_data, transform=_skip_empty_transform)
    assert [interleaved_mapping[index] for index in range(4)] == [
        expected[0],
        expected[0],
        expected[0],
        expected[1],
    ]
    with pytest.raises(ValueError, match="All transformed samples are empty"):
        InterleavedMappingDataset(interleaved_data[:2], transform=_skip_empty_transform)[0]
    assert (
        list(
            InterleavedIterableDataset(
                [{"value": 0, "ds_idx": 0, "source_name": "a"}], transform=_skip_empty_transform
            )
        )
        == []
    )

    def single_sample_transform(sample, source_name=None):
        if sample["value"] == 0:
            return None
        return {"value": sample["value"], "source_name": source_name}

    single_mapping = InterleavedMappingDataset(interleaved_data[:3], transform=single_sample_transform)
    assert single_mapping[0] == {"value": 1, "source_name": "b", "ds_idx": 1}
    assert list(InterleavedIterableDataset(interleaved_data[:3], transform=single_sample_transform)) == [
        {"value": 1, "source_name": "b", "ds_idx": 1},
        {"value": 2, "source_name": "a", "ds_idx": 0},
    ]


def test_dataset_transform_skip_fixed_and_dynamic_batching():
    from torch.utils.data import DataLoader

    from veomni.data.data_collator import MakeMicroBatchCollator, NoopDataCollator
    from veomni.data.dataset import (
        DynamicBatchingSizeDataset,
        IterativeDataset,
        MappingDataset,
        _MapStyleSamplerWrapper,
    )

    data = [{"value": index} for index in range(6)]
    mapping = MappingDataset(data, transform=_skip_empty_transform)
    fixed_collator = MakeMicroBatchCollator(num_micro_batch=2, internal_data_collator=NoopDataCollator())
    fixed_batches = list(DataLoader(mapping, batch_size=4, shuffle=False, collate_fn=fixed_collator))
    assert all(micro_batch for batch in fixed_batches for micro_batch in batch)
    assert [sample["value"] for batch in fixed_batches for micro_batch in batch for sample in micro_batch] == [
        2,
        2,
        2,
        5,
        5,
        5,
    ]

    dynamic_iterable = DynamicBatchingSizeDataset(
        IterativeDataset(data, transform=_skip_empty_transform),
        micro_batch_seq_length=2,
        ready_for_micro_batch_threshold=1,
        dynamic_batching_collate_fn=NoopDataCollator(),
        get_length_fn=_unit_length,
        save_by_idx=False,
    )
    dynamic_iterable_batches = list(dynamic_iterable)
    assert [sample["value"] for batch in dynamic_iterable_batches for sample in batch] == [2, 5]

    wrapped_mapping = _MapStyleSamplerWrapper(mapping, num_replicas=1, rank=0, shuffle=False, seed=0)
    dynamic_mapping = DynamicBatchingSizeDataset(
        wrapped_mapping,
        micro_batch_seq_length=2,
        ready_for_micro_batch_threshold=1,
        dynamic_batching_collate_fn=NoopDataCollator(),
        get_length_fn=_unit_length,
        save_by_idx=False,
    )
    dynamic_mapping_batches = list(dynamic_mapping)
    assert [sample["value"] for batch in dynamic_mapping_batches for sample in batch] == [2, 2, 2, 5, 5, 5]


def test_dataset_transform_skip_preserves_stateful_resume():
    from torchdata.stateful_dataloader import Stateful, StatefulDataLoader

    from veomni.data.dataset import IterativeDataset

    dataset = IterativeDataset(_StatefulValueIterable(), transform=_skip_empty_transform)
    assert isinstance(dataset, Stateful)
    loader = StatefulDataLoader(dataset, batch_size=None, num_workers=0)
    iterator = iter(loader)
    assert next(iterator) == [{"value": 2, "source_name": None}]
    state = loader.state_dict()
    assert state["dataset_state"] == {"dataset": {"cursor": 3}}

    resumed_inner = _StatefulValueIterable()
    resumed_loader = StatefulDataLoader(
        IterativeDataset(resumed_inner, transform=_skip_empty_transform), batch_size=None, num_workers=0
    )
    resumed_loader.load_state_dict(state)
    resumed_iterator = iter(resumed_loader)
    assert next(resumed_iterator) == [{"value": 5, "source_name": None}]
    assert resumed_inner.load_calls == 1


def test_dataset_transform_skip_pickle_round_trip():
    import pickle

    from veomni.data.dataset import InterleavedMappingDataset, IterativeDataset, MappingDataset

    mapping = MappingDataset([{"value": index} for index in range(6)], transform=_skip_empty_transform)
    restored_mapping = pickle.loads(pickle.dumps(mapping))
    assert [restored_mapping[index] for index in range(6)] == [mapping[index] for index in range(6)]

    iterative = IterativeDataset([{"value": index} for index in range(6)], transform=_skip_empty_transform)
    restored_iterative = pickle.loads(pickle.dumps(iterative))
    assert list(restored_iterative) == list(iterative)

    interleaved_data = [{"value": index, "ds_idx": index % 2, "source_name": f"s{index % 2}"} for index in range(6)]
    interleaved = InterleavedMappingDataset(interleaved_data, transform=_skip_empty_transform)
    restored_interleaved = pickle.loads(pickle.dumps(interleaved))
    assert [restored_interleaved[index] for index in range(6)] == [interleaved[index] for index in range(6)]


def test_dataset_transform_skip_multiprocess_mapping_loader():
    from torch.utils.data import DataLoader

    from veomni.data.dataset import MappingDataset

    dataset = MappingDataset([{"value": index} for index in range(6)], transform=_skip_empty_transform)
    rows = list(DataLoader(dataset, batch_size=None, num_workers=2, shuffle=False))
    assert [row[0]["value"] for row in rows] == [2, 2, 2, 5, 5, 5]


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


def test_packing_does_not_mutate_samples_reused_in_later_batches(monkeypatch):
    import veomni.data.data_collator as m

    monkeypatch.setattr(m, "get_parallel_state", lambda: _fake_ps(sp_enabled=False))
    records = [
        {"input_ids": torch.tensor([10, 11]), "attention_mask": torch.ones(2), "labels": torch.tensor([10, 11])},
        {"input_ids": torch.tensor([20, 21]), "attention_mask": torch.ones(2), "labels": torch.tensor([20, 21])},
    ]
    collator = m.MainCollator()
    packed = collator(records)
    assert torch.equal(packed["labels"], torch.tensor([[10, 11, IGNORE_INDEX, 21]]))
    assert "position_ids" not in records[0] and "position_ids" not in records[1]
    assert torch.equal(records[1]["labels"], torch.tensor([20, 21]))
    reordered = collator(list(reversed(records)))
    assert torch.equal(reordered["labels"], torch.tensor([[20, 21, IGNORE_INDEX, 11]]))
    repeated = collator([records[1], records[1]])
    assert torch.equal(repeated["labels"], torch.tensor([[20, 21, IGNORE_INDEX, 21]]))
    assert torch.equal(records[1]["labels"], torch.tensor([20, 21]))


def test_packing_keeps_sequence_classification_and_matrix_label_semantics(monkeypatch):
    import veomni.data.data_collator as m

    monkeypatch.setattr(m, "get_parallel_state", lambda: _fake_ps(sp_enabled=True))
    labels = [torch.tensor([10, 11]), torch.tensor([20, 21])]
    classified = m.PackingCollator(seq_classification=True)([{"labels": x} for x in labels])
    assert torch.equal(classified["labels"], torch.tensor([[10, 11, 20, 21]]))

    matrices = [torch.tensor([[1, 2], [3, 4]]), torch.tensor([[5, 6], [7, 8]])]
    packed = m.PackingCollator()([{"labels": x} for x in matrices])
    assert torch.equal(packed["labels"], torch.tensor([[[1, 2, -100, -100], [3, 4, 7, 8]]]))
    assert torch.equal(matrices[1], torch.tensor([[5, 6], [7, 8]]))
    collate_infos = {"labels": m.DataCollateInfo(pack_dim=0, sp_pad_scale=None)}
    packed_by_row = m.PackingCollator(collate_infos=collate_infos)([{"labels": x} for x in matrices])
    assert torch.equal(packed_by_row["labels"], torch.tensor([[1, 2], [3, 4], [-100, -100], [7, 8]]))
    assert torch.equal(matrices[1], torch.tensor([[5, 6], [7, 8]]))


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
