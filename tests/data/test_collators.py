import types

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.chat_template import add_mtp_labels
from veomni.utils.constants import IGNORE_INDEX
from veomni.utils.device import IS_NPU_AVAILABLE


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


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


@pytest.mark.parametrize(
    ("budget", "count_mode", "ratio", "pad_to_length"),
    [
        (0, "total", 1.5, 0),
        (6, "total", 1.5, 6),
        (8, "total", 1.5, 8),
        (4, "effective", 1.5, 6),
        (5, "effective", 1.25, 7),
    ],
)
def test_post_collator_and_base_rl_trainer_strip_fixed_length_tail_padding(
    monkeypatch, budget, count_mode, ratio, pad_to_length
):
    """Non-SP pad_to_length batches must yield identical split logits and RL loss as unpadded batches."""
    import veomni.data.data_collator as m
    import veomni.trainer.base_rl_trainer as rl_m
    import veomni.utils.loss_utils as loss_m
    from veomni.utils.loss_utils import count_loss_token

    ps = types.SimpleNamespace(sp_enabled=False, sp_size=1, sp_rank=0, fsdp_size=1)
    monkeypatch.setattr(m, "get_parallel_state", lambda: ps)
    monkeypatch.setattr(rl_m, "get_parallel_state", lambda: ps)
    monkeypatch.setattr(loss_m, "get_parallel_state", lambda: ps)

    # The last sample is a real one-token sequence, including when the pack fits exactly.
    samples = [
        {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}
        for ids in (torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([6]))
    ]
    # Three supervised tokens fit the effective budget even when the six input tokens exceed it.
    for sample in samples:
        sample["labels"][0] = IGNORE_INDEX

    trainer = rl_m.BaseRLTrainer.__new__(rl_m.BaseRLTrainer)
    train = types.SimpleNamespace(
        pad_to_length=budget, dyn_bsz_count_mode=count_mode, dyn_bsz_physical_overflow_ratio=ratio
    )
    trainer.args = types.SimpleNamespace(train=train)
    trainer.device = torch.device("cpu")
    trainer.LOG_SAMPLE = False
    trainer._build_preforward_postforward()
    assert trainer.pre_forward.pad_to_length == pad_to_length

    if count_mode == "effective":
        ids = torch.arange(pad_to_length + 1)
        oversized = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}
        assert torch.equal(trainer.preforward([oversized])["input_ids"][0], ids)
        with pytest.raises(AssertionError, match="pad_to_length"):
            trainer.preforward([oversized, samples[0]])

    batch = trainer.preforward(samples)
    assert batch["input_ids"].shape[-1] == (pad_to_length or 6)
    torch.manual_seed(0)
    valid_logits = torch.randn(6, 8)
    pad_size = max(0, pad_to_length - len(valid_logits))
    padded_logits = torch.nn.functional.pad(valid_logits, (0, 0, 0, pad_size), value=100.0)

    post_out = trainer.post_forward(types.SimpleNamespace(logits=padded_logits), batch)
    assert [len(chunk) for chunk in post_out.logits] == [3, 2, 1]
    assert torch.equal(torch.cat(post_out.logits), valid_logits)

    token_len = count_loss_token(batch)
    trainer.micro_batch_token_len = token_len
    trainer.micro_batches_token_len = token_len
    trainer.global_micro_batches_token_len = {k: float(v.item()) for k, v in token_len.items()}

    loss, loss_dict, _ = trainer.postforward(types.SimpleNamespace(logits=padded_logits), batch)
    expected_targets = torch.tensor([2, 3, IGNORE_INDEX, 5, IGNORE_INDEX, IGNORE_INDEX], dtype=torch.long)
    expected_loss = torch.nn.functional.cross_entropy(
        valid_logits.float(), expected_targets, ignore_index=IGNORE_INDEX
    )
    torch.testing.assert_close(loss, expected_loss)
    torch.testing.assert_close(loss_dict["foundation_loss"], expected_loss)

    # An unexpected length mismatch must still raise rather than silently truncating.
    bad_logits = torch.zeros(padded_logits.shape[0] + 1, 8)
    with pytest.raises(RuntimeError):
        trainer.post_forward(types.SimpleNamespace(logits=bad_logits), batch)

    if pad_size:
        # Reading the tensor scalar would fail on meta. The host length must take precedence.
        batch["tail_padding_length"] = torch.empty((), dtype=torch.int32, device="meta")
        host_out = trainer.post_forward(types.SimpleNamespace(logits=padded_logits), batch)
        assert [len(chunk) for chunk in host_out.logits] == [3, 2, 1]


@pytest.mark.parametrize("masked_tail", [0, 1])
def test_rl_warmup_respects_fixed_padding(masked_tail):
    from torch.utils.data.datapipes.iter import IterableWrapper

    from veomni.arguments import DataArguments, DataloaderConfig, ModelArguments, TrainingArguments, VeOmniArguments
    from veomni.trainer.base_rl_trainer import BaseRLTrainer

    trainer = BaseRLTrainer.__new__(BaseRLTrainer)
    trainer.args = VeOmniArguments(
        model=ModelArguments(model_path="weights"),
        data=DataArguments(
            train_path="dummy",
            max_seq_len=128,
            dyn_bsz_buffer_size=3,
            dataloader=DataloaderConfig(num_workers=0, pin_memory=False),
        ),
        train=TrainingArguments(pad_to_length=True, bsz_warmup_ratio=0.1, bsz_warmup_init_mbtoken=200),
    )
    trainer.args.compute_train_steps()
    trainer.device = torch.device("cpu")
    trainer.LOG_SAMPLE = False
    ids = torch.arange(64 + masked_tail)
    sample = {
        "input_ids": ids,
        "attention_mask": (ids < 64).long(),
        "labels": ids.masked_fill(ids >= 64, IGNORE_INDEX),
    }
    trainer.train_dataset = IterableWrapper([[sample]] * 3)
    trainer._build_dataloader()
    trainer._build_preforward_postforward()

    # All three samples fit the initial warmup budget, but only two fit the target of 128 counted tokens.
    first_pack = next(iter(trainer.train_dataloader))[0]
    assert len(first_pack) == 2
    # Masked tokens still occupy space in the packed tensor.
    assert torch.equal(trainer.preforward(first_pack)["input_ids"][0], ids.repeat(2))


# TODO: add omni data ci test
