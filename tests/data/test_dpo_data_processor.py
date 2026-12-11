import types

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.data_transform import process_dpo_example
from veomni.utils.constants import IGNORE_INDEX


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _fake_ps(sp_enabled: bool, sp_size: int = 1, sp_rank: int = 0):
    return types.SimpleNamespace(sp_enabled=sp_enabled, sp_size=sp_size, sp_rank=sp_rank)


class _FakeChatTemplate:
    """Returns messages directly as tokenized output, enabling deterministic tests."""

    def encode_messages(self, messages, max_seq_len=None):
        return {"input_ids": messages, "attention_mask": [1] * len(messages), "labels": [IGNORE_INDEX] + messages[1:]}


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=True):
        return list(range(len(text)))


# ---- process_dpo_example tests ----


def test_dpo_conversation_format():
    """Conversation-format DPO: flat 1-D concat with position_ids reset and correct keys."""
    sample = process_dpo_example({"chosen": [10, 20, 30], "rejected": [40, 50]}, chat_template=_FakeChatTemplate())[0]

    assert set(sample.keys()) == {"input_ids", "attention_mask", "labels", "position_ids"}
    assert sample["input_ids"].tolist() == [10, 20, 30, 40, 50]
    assert sample["position_ids"].tolist() == [0, 1, 2, 0, 1]
    assert sample["attention_mask"].sum().item() == 5
    for v in sample.values():
        assert v.ndim == 1


def test_dpo_plaintext_prompt_masking():
    """Plaintext DPO: prompt tokens masked with IGNORE_INDEX in both chosen and rejected."""
    sample = process_dpo_example({"prompt": "ab", "chosen": "cd", "rejected": "efg"}, tokenizer=_FakeTokenizer())[0]

    chosen_len, rejected_len = 4, 5  # "abcd"=4, "abefg"=5
    assert sample["input_ids"].shape == (chosen_len + rejected_len,)
    assert sample["position_ids"].tolist() == [*range(chosen_len), *range(rejected_len)]
    assert sample["labels"][:2].tolist() == [IGNORE_INDEX, IGNORE_INDEX]
    assert sample["labels"][chosen_len : chosen_len + 2].tolist() == [IGNORE_INDEX, IGNORE_INDEX]


def test_dpo_nullable_weights_are_treated_as_absent():
    sample = {"chosen": "cd", "rejected": "ef", "loss_weight": None, "loss_weights": None}
    assert process_dpo_example(sample, tokenizer=_FakeTokenizer())[0]["input_ids"].numel() == 4

    class NullableTemplate:
        def encode_messages(self, messages, max_seq_len=None):
            return {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2], "loss_weights": None}

    message = {"role": "assistant", "content": "answer", "loss_weight": None}
    result = process_dpo_example({"chosen": [message], "rejected": [message]}, chat_template=NullableTemplate())
    assert result[0]["input_ids"].numel() == 4


def test_dpo_plaintext_truncation():
    """max_seq_len truncates each sequence independently before concatenation."""
    sample = process_dpo_example({"chosen": "abcdefgh", "rejected": "xyz"}, tokenizer=_FakeTokenizer(), max_seq_len=4)[
        0
    ]

    assert sample["input_ids"].shape == (4 + 3,)
    assert sample["position_ids"].tolist() == [0, 1, 2, 3, 0, 1, 2]


# ---- MainCollator integration tests ----


def _make_flat_dpo_sample(chosen_ids, rejected_ids):
    c = torch.tensor(chosen_ids, dtype=torch.long)
    r = torch.tensor(rejected_ids, dtype=torch.long)
    return {
        "input_ids": torch.cat([c, r]),
        "attention_mask": torch.ones(len(chosen_ids) + len(rejected_ids), dtype=torch.long),
        "labels": torch.cat([c, r]),
        "position_ids": torch.cat([torch.arange(len(chosen_ids)), torch.arange(len(rejected_ids))]),
    }


def test_dpo_main_collator_sp_disabled(monkeypatch):
    """MainCollator packs flat DPO samples; position_ids resets mark sequence boundaries."""
    import veomni.data.data_collator as m

    monkeypatch.setattr(m, "get_parallel_state", lambda: _fake_ps(sp_enabled=False))

    s1 = _make_flat_dpo_sample([1, 2, 3], [4, 5, 6])
    s2 = _make_flat_dpo_sample([7, 8], [9, 10])
    s1.update(ds_idx=3, source_name="train/a")
    s2.update(ds_idx=4, source_name="train/b")
    batch = m.MainCollator()([s1, s2])

    assert batch["input_ids"].view(-1).tolist() == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert batch["position_ids"].view(-1).tolist() == [0, 1, 2, 0, 1, 2, 0, 1, 0, 1]
    assert batch["cu_seq_lens_q"].tolist() == [0, 3, 6, 8, 10]
    assert batch["ds_idx"].tolist() == [3, 4]
    assert batch["source_name"] == ["train/a", "train/b"]
    assert batch["position_ids"].eq(0).sum().item() == 2 * batch["ds_idx"].numel()


@pytest.mark.parametrize("pad_to_length", [0, 8])
def test_dpo_forward_excludes_fixed_length_tail_padding(pad_to_length):
    from veomni.data.data_collator import MainCollator, PostCollator
    from veomni.trainer.text_dpo_trainer import TextDPOTrainer

    class FixedLogProbModel(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            log_probs = -torch.arange(1, input_ids.numel() + 1, dtype=torch.float32).view_as(input_ids)
            return types.SimpleNamespace(fused_linear_aux=types.SimpleNamespace(log_probs=log_probs))

    trainer = TextDPOTrainer.__new__(TextDPOTrainer)
    trainer.base = types.SimpleNamespace(args=types.SimpleNamespace(dpo_config=None))
    trainer.post_forward = PostCollator()
    batch = MainCollator(pad_to_length=pad_to_length)([_make_flat_dpo_sample([1, 2, 3], [4, 5])])

    chosen, rejected = trainer.concatenated_forward(FixedLogProbModel(), batch)

    torch.testing.assert_close(chosen, torch.tensor([-3.0]))
    torch.testing.assert_close(rejected, torch.tensor([-4.0]))


def test_dpo_main_collator_sp_enabled(monkeypatch):
    """MainCollator packs and SP-slices flat DPO samples."""
    import veomni.data.data_collator as m

    monkeypatch.setattr(m, "get_parallel_state", lambda: _fake_ps(sp_enabled=True, sp_size=2, sp_rank=0))

    batch = m.MainCollator()([_make_flat_dpo_sample([1, 2, 3, 4], [5, 6, 7, 8])])
    assert batch["input_ids"].view(-1).shape[0] == 4  # 8 tokens / sp_size=2


@pytest.mark.parametrize("provenance", [False, True])
def test_dpo_rejects_explicit_loss_weight_before_rendering(provenance):
    messages = [{"role": "assistant", "content": "answer", "loss_weight": 0.25}]
    with pytest.raises(ValueError, match="DPO does not support token loss_weights"):
        process_dpo_example(
            {"chosen": messages, "rejected": [{"role": "assistant", "content": "other"}]},
            chat_template=_FakeChatTemplate(),
            record_segment_provenance=provenance,
        )


def test_dpo_rejects_weights_returned_by_template():
    class WeightedTemplate(_FakeChatTemplate):
        def encode_messages(self, messages, max_seq_len=None):
            result = super().encode_messages(messages, max_seq_len)
            result["loss_weights"] = [0.25] * len(messages)
            return result

    with pytest.raises(ValueError, match="DPO does not support token loss_weights"):
        process_dpo_example({"chosen": [10, 20], "rejected": [30, 40]}, chat_template=WeightedTemplate())


@pytest.mark.parametrize("key", ["loss_weight", "loss_weights"])
def test_dpo_rejects_weighted_input_without_silently_dropping_it(key):
    with pytest.raises(ValueError, match="does not support token loss_weights"):
        process_dpo_example({"chosen": "a", "rejected": "b", key: 0.5}, tokenizer=_FakeTokenizer())
    with pytest.raises(ValueError, match="does not support token loss_weights"):
        process_dpo_example(
            {"chosen": [{"role": "assistant", key: 0.5}], "rejected": []}, chat_template=_FakeChatTemplate()
        )


@pytest.mark.parametrize("key", ["loss_weights"])
def test_dpo_rejects_template_produced_weights(key):
    class WeightedTemplate(_FakeChatTemplate):
        def encode_messages(self, messages, max_seq_len=None):
            result = super().encode_messages(messages, max_seq_len=max_seq_len)
            result[key] = [0.5] * len(messages)
            return result

    with pytest.raises(ValueError, match="does not support token loss_weights"):
        process_dpo_example({"chosen": [1, 2], "rejected": [3, 4]}, chat_template=WeightedTemplate())


@pytest.mark.parametrize("key", ["loss_weight", "loss_weights"])
def test_dpo_provenance_render_rejects_template_produced_weights(key):
    from veomni.data.data_transform import _dpo_conversation_encodings

    class WeightedTemplate(_FakeChatTemplate):
        def encode_messages(self, messages, max_seq_len=None):
            return {key: [0.5]}

    chosen = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    rejected = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "b"}]
    with pytest.raises(ValueError, match="DPO does not support token loss_weights"):
        _dpo_conversation_encodings(WeightedTemplate(), chosen, rejected, 32)
