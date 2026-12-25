from types import SimpleNamespace

import pytest
import torch

import veomni.utils.loss_utils as loss_utils
from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.utils.constants import IGNORE_INDEX


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def test_reduce_global_loss_token_reduces_each_denominator_once(monkeypatch):
    calls = []

    def fake_all_reduce(value, op="mean", group=None):
        calls.append((value, op, group))
        return value + 10

    monkeypatch.setattr(loss_utils, "all_reduce", fake_all_reduce)

    reduced = loss_utils.reduce_global_loss_token(
        {
            "foundation_tokens": torch.tensor(3),
            "extra_tokens": torch.tensor(0),
        }
    )

    assert reduced == {"foundation_tokens": 13, "extra_tokens": 10}
    assert calls == [(3, "sum", None), (0, "sum", None)]


def test_mean_global_loss_reuses_pre_reduced_denominator(monkeypatch):
    def fail_all_reduce(*args, **kwargs):
        raise AssertionError("denominator should already be reduced")

    monkeypatch.setattr(loss_utils, "all_reduce", fail_all_reduce)
    monkeypatch.setattr(
        loss_utils,
        "get_parallel_state",
        lambda: SimpleNamespace(sp_enabled=False, fsdp_size=2),
    )

    loss_dict = loss_utils.mean_global_loss(
        {"foundation_loss": torch.tensor(4.0)},
        {"foundation_tokens": torch.tensor(3)},
        {"foundation_tokens": torch.tensor(5)},
        {"foundation_tokens": 6},
    )

    assert loss_dict["foundation_loss"].item() == pytest.approx(4.0)


def test_mean_global_loss_falls_back_to_reducing_denominator(monkeypatch):
    calls = []

    def fake_all_reduce(value, op="mean", group=None):
        calls.append((value, op, group))
        return value * 2

    monkeypatch.setattr(loss_utils, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(
        loss_utils,
        "get_parallel_state",
        lambda: SimpleNamespace(sp_enabled=False, fsdp_size=1),
    )

    loss_dict = loss_utils.mean_global_loss(
        {"foundation_loss": torch.tensor(4.0)},
        {"foundation_tokens": torch.tensor(2)},
        {"foundation_tokens": torch.tensor(5)},
    )

    assert loss_dict["foundation_loss"].item() == pytest.approx(0.8)
    assert calls == [(5, "sum", None)]


def test_count_loss_token_accumulates_extra_label_keys_across_micro_batches():
    micro_batch = {
        "labels": torch.tensor([[1, 2, 3, IGNORE_INDEX]]),
        "mtp_labels": torch.tensor([[3, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]]),
    }

    single = loss_utils.count_loss_token(micro_batch)
    assert single["foundation_tokens"].item() == 3
    assert single["mtp_tokens"].item() == 1

    accumulated = loss_utils.count_loss_token([micro_batch, micro_batch, micro_batch])
    assert accumulated["foundation_tokens"].item() == 9
    assert accumulated["mtp_tokens"].item() == 3


def test_count_loss_token_handles_several_extra_label_keys():
    token_len = loss_utils.count_loss_token(
        {
            "labels": torch.tensor([[1, 2]]),
            "mtp_labels": torch.tensor([[2, IGNORE_INDEX]]),
            "image_labels": torch.tensor([[7, 8]]),
        }
    )
    assert token_len["mtp_tokens"].item() == 1
    assert token_len["image_tokens"].item() == 2


def test_count_loss_token_skips_padding_micro_batches():
    micro_batch = {"labels": torch.tensor([[1, 2, IGNORE_INDEX]])}
    padding_micro_batch = {**micro_batch, "padding_flag": True}

    assert loss_utils.count_loss_token(padding_micro_batch)["foundation_tokens"].item() == 0

    token_len = loss_utils.count_loss_token([micro_batch, padding_micro_batch, padding_micro_batch])
    assert token_len["foundation_tokens"].item() == 2


def test_count_loss_token_keeps_zero_counts_for_padding_extra_label_keys():
    micro_batch = {
        "labels": torch.tensor([[1, 2, IGNORE_INDEX]]),
        "mtp_labels": torch.tensor([[3, IGNORE_INDEX, IGNORE_INDEX]]),
    }
    padding_micro_batch = {**micro_batch, "padding_flag": True}

    padding_token_len = loss_utils.count_loss_token(padding_micro_batch)
    assert padding_token_len["foundation_tokens"].item() == 0
    assert padding_token_len["mtp_tokens"].item() == 0

    token_len = loss_utils.count_loss_token([micro_batch, padding_micro_batch])
    assert token_len["foundation_tokens"].item() == 2
    assert token_len["mtp_tokens"].item() == 1


def test_mean_global_loss_reads_zero_counts_of_a_padding_micro_batch(monkeypatch):
    monkeypatch.setattr(
        loss_utils,
        "get_parallel_state",
        lambda: SimpleNamespace(sp_enabled=False, fsdp_size=1),
    )
    padding_micro_batch = {
        "labels": torch.tensor([[1, 2, IGNORE_INDEX]]),
        "mtp_labels": torch.tensor([[3, IGNORE_INDEX, IGNORE_INDEX]]),
        "padding_flag": True,
    }

    loss_dict = loss_utils.mean_global_loss(
        {"foundation_loss": torch.tensor(2.0), "mtp_loss": torch.tensor(3.0)},
        loss_utils.count_loss_token(padding_micro_batch),
        {"foundation_tokens": torch.tensor(2), "mtp_tokens": torch.tensor(1)},
        {"foundation_tokens": 2, "mtp_tokens": 1},
    )

    assert loss_dict["foundation_loss"].item() == 0.0
    assert loss_dict["mtp_loss"].item() == 0.0


def test_mean_global_loss_uses_independent_denominators_for_unequal_micro_batches(monkeypatch):
    monkeypatch.setattr(
        loss_utils,
        "get_parallel_state",
        lambda: SimpleNamespace(sp_enabled=False, fsdp_size=1),
    )
    global_tokens = {"foundation_tokens": 6, "mtp_tokens": 2}

    first = loss_utils.mean_global_loss(
        {"foundation_loss": torch.tensor(2.0), "mtp_loss": torch.tensor(0.0)},
        {"foundation_tokens": torch.tensor(4), "mtp_tokens": torch.tensor(0)},
        {"foundation_tokens": torch.tensor(6), "mtp_tokens": torch.tensor(2)},
        global_tokens,
    )
    second = loss_utils.mean_global_loss(
        {"foundation_loss": torch.tensor(4.0), "mtp_loss": torch.tensor(6.0)},
        {"foundation_tokens": torch.tensor(2), "mtp_tokens": torch.tensor(2)},
        {"foundation_tokens": torch.tensor(6), "mtp_tokens": torch.tensor(2)},
        global_tokens,
    )

    assert first["foundation_loss"].item() + second["foundation_loss"].item() == pytest.approx(8 / 3)
    assert first["mtp_loss"].item() + second["mtp_loss"].item() == pytest.approx(6.0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mean_global_loss_preserves_precision_with_large_tensor_denominators(monkeypatch, dtype):
    monkeypatch.setattr(
        loss_utils,
        "get_parallel_state",
        lambda: SimpleNamespace(sp_enabled=False, fsdp_size=2),
    )
    # 131072 exceeds float16 max (65504) and bfloat16 7-bit mantissa granularity;
    # tensor denominators must scale in float32 before casting back to loss dtype.
    loss_dict = loss_utils.mean_global_loss(
        {"foundation_loss": torch.tensor(2.0, dtype=dtype)},
        {"foundation_tokens": torch.tensor(65536, dtype=torch.int64)},
        {"foundation_tokens": torch.tensor(65536, dtype=torch.int64)},
        {"foundation_tokens": torch.tensor(131072, dtype=torch.int64)},
    )
    assert loss_dict["foundation_loss"].dtype == dtype
    assert loss_dict["foundation_loss"].item() == pytest.approx(2.0)
