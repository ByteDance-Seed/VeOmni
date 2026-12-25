import types
from contextlib import nullcontext

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.data_transform import process_dpo_example
from veomni.utils.constants import IGNORE_INDEX


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _fake_ps(sp_enabled: bool, sp_size: int = 1, sp_rank: int = 0):
    return types.SimpleNamespace(sp_enabled=sp_enabled, sp_size=sp_size, sp_rank=sp_rank, dp_size=1, dp_group=None)


class _FakeChatTemplate:
    """Returns messages directly as tokenized output, enabling deterministic tests."""

    def encode_messages(self, messages, max_seq_len=None):
        return {"input_ids": messages, "attention_mask": [1] * len(messages), "labels": [IGNORE_INDEX] + messages[1:]}


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=True):
        return list(range(len(text)))

    def decode(self, ids, skip_special_tokens=True, **kwargs):
        return "".join(chr(ord("a") + token_id) for token_id in ids)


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


def test_dpo_plaintext_truncation():
    """max_seq_len truncates each sequence independently before concatenation."""
    sample = process_dpo_example({"chosen": "abcdefgh", "rejected": "xyz"}, tokenizer=_FakeTokenizer(), max_seq_len=4)[
        0
    ]

    assert sample["input_ids"].shape == (4 + 3,)
    assert sample["position_ids"].tolist() == [0, 1, 2, 3, 0, 1, 2]


def test_dpo_plaintext_truncation_keeps_response_when_prompt_encoding_appends_eos():
    """The prompt's separately encoded EOS is not part of the full encoding's prefix."""

    class _EosAppendingTokenizer:
        def encode(self, text, add_special_tokens=True):
            ids = [ord(char) for char in text]
            return [1, *ids, 2] if add_special_tokens else ids

        def decode(self, ids, skip_special_tokens=True, **kwargs):
            return "".join(chr(token_id) for token_id in ids if token_id not in (1, 2))

    sample = process_dpo_example(
        {"prompt": "ab", "chosen": "c", "rejected": "d"},
        tokenizer=_EosAppendingTokenizer(),
        max_seq_len=4,
    )[0]

    # Full encoding [1, 'a', 'b', 'c', 2] truncated to four tokens keeps the
    # response token 'c' at index 3 supervised, despite prompt encode being
    # [1, 'a', 'b', 2].
    assert sample["input_ids"].tolist() == [1, ord("a"), ord("b"), ord("c"), 1, ord("a"), ord("b"), ord("d")]
    assert sample["labels"].tolist() == [
        IGNORE_INDEX,
        IGNORE_INDEX,
        IGNORE_INDEX,
        ord("c"),
        IGNORE_INDEX,
        IGNORE_INDEX,
        IGNORE_INDEX,
        ord("d"),
    ]


def test_dpo_plaintext_offsets_mask_prompt_only_tokens_after_bpe_merge():
    """BPE can retokenize prompt text when the response is appended; offsets stay authoritative."""
    pieces = {
        "Xabc": [(55, (0, 1)), (39305, (1, 4))],
        "Xabcd": [(55, (0, 1)), (397, (1, 3)), (10210, (3, 5))],
        "Xabcd!": [(55, (0, 1)), (397, (1, 3)), (10210, (3, 5)), (33, (5, 6))],
    }

    class _BpeTokenizer:
        eos_token_id = None

        def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
            encoded = pieces[text]
            return {
                "input_ids": [token_id for token_id, _ in encoded],
                "offset_mapping": [offset for _, offset in encoded],
            }

    sample = process_dpo_example(
        {"prompt": "Xabc", "chosen": "d", "rejected": "d!"},
        tokenizer=_BpeTokenizer(),
        max_seq_len=2,
    )[0]

    # Both retained chosen/rejected tokens are prompt-only text ("X", "ab");
    # the response token "cd" is truncated away, so no token is supervised.
    assert sample["input_ids"].tolist() == [55, 397, 55, 397]
    assert sample["labels"].tolist() == [IGNORE_INDEX] * 4

    unclipped = process_dpo_example(
        {"prompt": "Xabc", "chosen": "d", "rejected": "d!"},
        tokenizer=_BpeTokenizer(),
        max_seq_len=3,
    )[0]
    # "cd" overlaps the response character, so it is supervised.
    assert unclipped["labels"][:3].tolist() == [IGNORE_INDEX, IGNORE_INDEX, 10210]


def test_dpo_plaintext_slow_tokenizer_fallback_uses_decoded_boundary():
    """Without offset support, decoded prefixes still mask BPE-merged prompt-only tokens."""
    pieces = {
        "Xabc": [55, 39305],
        "Xabcd": [55, 397, 10210],
        "Xabcd!": [55, 397, 10210, 33],
    }
    texts = {55: "X", 39305: "abc", 397: "ab", 10210: "cd", 33: "!"}

    class _SlowBpeTokenizer:
        def encode(self, text, add_special_tokens=True):
            return pieces[text]

        def decode(self, ids, skip_special_tokens=True):
            return "".join(texts[token_id] for token_id in ids)

    sample = process_dpo_example(
        {"prompt": "Xabc", "chosen": "d", "rejected": "d!"},
        tokenizer=_SlowBpeTokenizer(),
        max_seq_len=2,
    )[0]
    assert sample["input_ids"].tolist() == [55, 397, 55, 397]
    assert sample["labels"].tolist() == [IGNORE_INDEX] * 4

    unclipped = process_dpo_example(
        {"prompt": "Xabc", "chosen": "d", "rejected": "d!"},
        tokenizer=_SlowBpeTokenizer(),
        max_seq_len=3,
    )[0]
    assert unclipped["labels"][:3].tolist() == [IGNORE_INDEX, IGNORE_INDEX, 10210]


def test_dpo_plaintext_offsets_do_not_supervise_leading_bos_sharing_eos_id():
    """A leading BOS with the same id as EOS must stay masked in offset mode."""
    pieces = {
        "abc": [(2, (0, 0)), (10, (0, 1)), (11, (1, 2)), (12, (2, 3)), (2, (0, 0))],
        "abd": [(2, (0, 0)), (10, (0, 1)), (11, (1, 2)), (13, (2, 3)), (2, (0, 0))],
    }

    class _SharedBosEosTokenizer:
        eos_token_id = 2

        def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
            encoded = pieces[text]
            return {
                "input_ids": [token_id for token_id, _ in encoded],
                "offset_mapping": [offset for _, offset in encoded],
            }

    sample = process_dpo_example(
        {"prompt": "ab", "chosen": "c", "rejected": "d"},
        tokenizer=_SharedBosEosTokenizer(),
        max_seq_len=5,
    )[0]

    assert sample["input_ids"].tolist() == [2, 10, 11, 12, 2, 2, 10, 11, 13, 2]
    assert sample["labels"].tolist() == [
        IGNORE_INDEX,
        IGNORE_INDEX,
        IGNORE_INDEX,
        12,
        2,
        IGNORE_INDEX,
        IGNORE_INDEX,
        IGNORE_INDEX,
        13,
        2,
    ]


def test_dpo_plaintext_slow_tokenizer_keeps_response_special_token_supervision():
    """Response special-token literals skipped by decode stay supervised."""
    pieces = {
        "ab": [1, 2],
        "ab<think>c": [1, 2, 9, 3],
        "abz": [1, 2, 4],
    }
    texts = {1: "a", 2: "b", 3: "c", 4: "z"}

    class _SpecialTokenTokenizer:
        def encode(self, text, add_special_tokens=True):
            return pieces[text]

        def decode(self, ids, skip_special_tokens=True, **kwargs):
            parts = []
            for token_id in ids:
                if token_id == 9:
                    if not skip_special_tokens:
                        parts.append("<think>")
                else:
                    parts.append(texts[token_id])
            return "".join(parts)

    sample = process_dpo_example(
        {"prompt": "ab", "chosen": "<think>c", "rejected": "z"},
        tokenizer=_SpecialTokenTokenizer(),
        max_seq_len=3,
    )[0]

    assert sample["input_ids"].tolist() == [1, 2, 9, 1, 2, 4]
    assert sample["labels"].tolist() == [IGNORE_INDEX, IGNORE_INDEX, 9, IGNORE_INDEX, IGNORE_INDEX, 4]


def test_dpo_plaintext_slow_tokenizer_allows_prompt_special_token_literal():
    """A prompt containing a registered special-token literal still round-trips."""
    pieces = {
        "ab<think>": [1, 2, 9],
        "ab<think>c": [1, 2, 9, 3],
        "ab<think>z": [1, 2, 9, 4],
    }
    texts = {1: "a", 2: "b", 3: "c", 4: "z"}

    class _PromptSpecialTokenizer:
        def encode(self, text, add_special_tokens=True):
            return pieces[text]

        def decode(self, ids, skip_special_tokens=True, **kwargs):
            parts = []
            for token_id in ids:
                if token_id == 9:
                    if not skip_special_tokens:
                        parts.append("<think>")
                else:
                    parts.append(texts[token_id])
            return "".join(parts)

    sample = process_dpo_example(
        {"prompt": "ab<think>", "chosen": "c", "rejected": "z"},
        tokenizer=_PromptSpecialTokenizer(),
        max_seq_len=4,
    )[0]

    assert sample["input_ids"].tolist() == [1, 2, 9, 3, 1, 2, 9, 4]
    assert sample["labels"].tolist() == [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 3] + [
        IGNORE_INDEX,
        IGNORE_INDEX,
        IGNORE_INDEX,
        4,
    ]


def test_dpo_plaintext_slow_tokenizer_masks_incomplete_prompt_byte():
    """Consecutive incomplete prompt-byte prefixes that both decode to U+FFFD stay masked."""
    byte_map = {1: b"\xe2", 2: b"\x82\xac", 3: b"\x82", 4: b"\xac", 5: b"x"}

    class _ByteMergeTokenizer:
        def encode(self, text, add_special_tokens=True):
            return {"\u20ac": [1, 2], "\u20acx": [1, 3, 4, 5]}[text]

        def decode(self, ids, skip_special_tokens=True, **kwargs):
            return b"".join(byte_map[token_id] for token_id in ids).decode("utf-8", errors="replace")

    sample = process_dpo_example(
        {"prompt": "\u20ac", "chosen": "x", "rejected": "x"},
        tokenizer=_ByteMergeTokenizer(),
        max_seq_len=2,
    )[0]

    assert sample["input_ids"].tolist() == [1, 3, 1, 3]
    assert sample["labels"].tolist() == [IGNORE_INDEX] * 4


def test_dpo_plaintext_slow_tokenizer_empty_prompt_masks_full_auto_prefix():
    """An automatic [BOS, LANG] prefix for an empty prompt is fully masked."""
    content = {"": [], "ab": [10, 11], "cd": [12, 13]}
    texts = {1: "<bos>", 2: "<lang>", 3: "<eos>", 10: "a", 11: "b", 12: "c", 13: "d"}

    class _MultiPrefixTokenizer:
        def encode(self, text, add_special_tokens=True):
            ids = content[text]
            return [1, 2, *ids, 3] if add_special_tokens else list(ids)

        def decode(self, ids, skip_special_tokens=True, **kwargs):
            if skip_special_tokens:
                return "".join(texts[token_id] for token_id in ids if token_id not in (1, 2, 3))
            return "".join(texts[token_id] for token_id in ids)

    sample = process_dpo_example(
        {"prompt": "", "chosen": "ab", "rejected": "cd"},
        tokenizer=_MultiPrefixTokenizer(),
        max_seq_len=5,
    )[0]

    assert sample["input_ids"].tolist() == [1, 2, 10, 11, 3, 1, 2, 12, 13, 3]
    assert sample["labels"].tolist() == [
        IGNORE_INDEX,
        IGNORE_INDEX,
        10,
        11,
        3,
        IGNORE_INDEX,
        IGNORE_INDEX,
        12,
        13,
        3,
    ]


def test_dpo_plaintext_slow_tokenizer_empty_prompt_without_prefix_supervises_special():
    """Without an automatic prefix, a response-initial special literal stays supervised."""
    pieces = {"": [], "<think>c": [9, 3], "<think>d": [9, 4]}

    class _NoPrefixTokenizer:
        def encode(self, text, add_special_tokens=True):
            return pieces[text]

        def decode(self, ids, skip_special_tokens=True, **kwargs):
            parts = []
            for token_id in ids:
                if token_id == 9:
                    if not skip_special_tokens:
                        parts.append("<think>")
                else:
                    parts.append({3: "c", 4: "d"}[token_id])
            return "".join(parts)

    sample = process_dpo_example(
        {"prompt": "", "chosen": "<think>c", "rejected": "<think>d"},
        tokenizer=_NoPrefixTokenizer(),
        max_seq_len=2,
    )[0]

    assert sample["input_ids"].tolist() == [9, 3, 9, 4]
    assert sample["labels"].tolist() == [9, 3, 9, 4]


def test_dpo_plaintext_slow_tokenizer_preserves_literal_prompt_replacement_char():
    """A literal U+FFFD in the prompt must not hide an incomplete response byte."""
    byte_map = {
        1: b"a",
        2: b"b",
        3: b"\xef",
        4: b"\xbf",
        5: b"\xbd",
        6: b"\xe2",
        7: b"\x82",
        8: b"\xac",
    }
    prompt = "ab\ufffd"
    response = "\u20ac"

    class _LiteralReplacementTokenizer:
        def encode(self, text, add_special_tokens=True):
            mapping = {
                prompt: [1, 2, 3, 4, 5],
                prompt + response: [1, 2, 3, 4, 5, 6, 7, 8],
            }
            return mapping[text]

        def decode(self, ids, skip_special_tokens=True, **kwargs):
            return b"".join(byte_map[token_id] for token_id in ids).decode("utf-8", errors="replace")

    sample = process_dpo_example(
        {"prompt": prompt, "chosen": response, "rejected": response},
        tokenizer=_LiteralReplacementTokenizer(),
        max_seq_len=6,
    )[0]

    assert sample["input_ids"].tolist() == [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6]
    assert sample["labels"].tolist() == ([IGNORE_INDEX] * 5 + [6]) * 2


def test_dpo_plaintext_rejects_normalizing_tokenizer_without_offsets():
    """A lowercase-normalizing tokenizer cannot align decoded prefixes to the prompt."""
    pieces = {
        "Xabc": [1, 2],
        "Xabcd": [1, 3, 4],
        "Xabcd!": [1, 3, 4, 5],
    }
    texts = {1: "x", 2: "abc", 3: "ab", 4: "cd", 5: "!"}

    class _LowercasingTokenizer:
        def encode(self, text, add_special_tokens=True):
            return pieces[text]

        def decode(self, ids, skip_special_tokens=True, **kwargs):
            return "".join(texts[token_id] for token_id in ids)

    with pytest.raises(ValueError, match="return_offsets_mapping"):
        process_dpo_example(
            {"prompt": "Xabc", "chosen": "d", "rejected": "d!"},
            tokenizer=_LowercasingTokenizer(),
            max_seq_len=2,
        )


def test_dpo_plaintext_slow_tokenizer_partial_utf8_response_is_supervised():
    """A multi-byte response token split across byte-level tokens stays supervised."""
    byte_map = {1: b"a", 2: b"b", 3: b"\xe2", 4: b"\x82", 5: b"\xac"}

    class _ByteLevelSlowTokenizer:
        def encode(self, text, add_special_tokens=True):
            return {"ab": [1, 2], "ab€": [1, 2, 3, 4, 5]}[text]

        def decode(self, ids, skip_special_tokens=True, **kwargs):
            return b"".join(byte_map[token_id] for token_id in ids).decode("utf-8", errors="replace")

    sample = process_dpo_example(
        {"prompt": "ab", "chosen": "€", "rejected": "€"},
        tokenizer=_ByteLevelSlowTokenizer(),
    )[0]
    assert sample["input_ids"].tolist() == [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    assert sample["labels"].tolist() == [IGNORE_INDEX, IGNORE_INDEX, 3, 4, 5, IGNORE_INDEX, IGNORE_INDEX, 3, 4, 5]


def test_dpo_plaintext_real_byte_level_tokenizer_partial_utf8_response_is_supervised():
    """Tokenizers byte-level BPE output through an encode/decode-only tokenizer keeps all byte tokens."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    def bytes_to_unicode():
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        extra = 0
        for byte in range(256):
            if byte not in bs:
                bs.append(byte)
                cs.append(256 + extra)
                extra += 1
        return dict(zip(bs, [chr(code) for code in cs]))

    byte_encoder = bytes_to_unicode()
    backend = Tokenizer(models.BPE(vocab={byte_encoder[byte]: byte for byte in range(256)}, merges=[], unk_token=None))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()

    class _EncodeDecodeTokenizer:
        def encode(self, text, add_special_tokens=True):
            return backend.encode(text).ids

        def decode(self, ids, skip_special_tokens=True, **kwargs):
            return backend.decode(ids, skip_special_tokens=skip_special_tokens)

    sample = process_dpo_example(
        {"prompt": "ab", "chosen": "€", "rejected": "€"},
        tokenizer=_EncodeDecodeTokenizer(),
    )[0]
    expected_ids = [97, 98, 226, 130, 172]
    expected_labels = [IGNORE_INDEX, IGNORE_INDEX, 226, 130, 172]
    assert sample["input_ids"].tolist() == expected_ids * 2
    assert sample["labels"].tolist() == expected_labels * 2


def test_dpo_plaintext_rejects_tokenizer_without_offsets_or_decode():
    class _EncodeOnlyTokenizer:
        def encode(self, text, add_special_tokens=True):
            return list(range(len(text)))

    with pytest.raises(ValueError, match="return_offsets_mapping"):
        process_dpo_example({"prompt": "ab", "chosen": "cd", "rejected": "ef"}, tokenizer=_EncodeOnlyTokenizer())


def test_dpo_plaintext_prompt_longer_than_truncation():
    """A prompt longer than max_seq_len must keep labels aligned with input_ids."""
    sample = process_dpo_example(
        {"prompt": "abcdef", "chosen": "gh", "rejected": "ij"}, tokenizer=_FakeTokenizer(), max_seq_len=4
    )[0]

    assert sample["input_ids"].shape == (8,)
    assert sample["labels"].shape == sample["input_ids"].shape
    assert sample["labels"].tolist() == [IGNORE_INDEX] * 8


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


def test_dpo_supervised_pair_mask_keeps_trailing_one_token_segment(monkeypatch):
    """An unpadded pack whose last rejected answer is one token keeps all pairs."""
    import veomni.data.data_collator as m
    import veomni.trainer.text_dpo_trainer as dpo_trainer
    from veomni.data.data_collator import MainCollator

    monkeypatch.setattr(m, "get_parallel_state", lambda: _fake_ps(sp_enabled=False))
    monkeypatch.setattr(dpo_trainer, "get_parallel_state", lambda: _fake_ps(sp_enabled=False))

    batch = MainCollator()(
        [
            _make_flat_dpo_sample([1, 2], [3, 4]),
            _make_flat_dpo_sample([5, 6], [7, 8]),
            _make_flat_dpo_sample([9, 10, 11], [12]),
        ]
    )
    assert batch["cu_seq_lens_q"].tolist() == [0, 2, 4, 6, 8, 11, 12]
    assert "tail_padding_length" not in batch

    trainer = dpo_trainer.TextDPOTrainer.__new__(dpo_trainer.TextDPOTrainer)
    # The trailing 1-token rejected segment has no shifted supervised label, so
    # its pair is masked out; the first two pairs stay supervised.
    assert trainer.supervised_pair_mask(batch).tolist() == [True, True, False]


def test_dpo_supervised_pair_mask_flags_pairs_without_supervised_tokens(monkeypatch):
    """A pair truncated down to prompt tokens only keeps no supervised token."""
    import veomni.data.data_collator as m
    import veomni.trainer.text_dpo_trainer as dpo_trainer
    from veomni.data.data_collator import PostCollator

    monkeypatch.setattr(m, "get_parallel_state", lambda: _fake_ps(sp_enabled=False))
    monkeypatch.setattr(dpo_trainer, "get_parallel_state", lambda: _fake_ps(sp_enabled=False))

    unsupervised = _make_flat_dpo_sample([1, 2], [1, 2])
    unsupervised["labels"] = torch.full((4,), IGNORE_INDEX, dtype=torch.long)
    batch = m.MainCollator()([_make_flat_dpo_sample([1, 2, 3], [4, 5]), unsupervised])

    trainer = dpo_trainer.TextDPOTrainer.__new__(dpo_trainer.TextDPOTrainer)
    trainer.post_forward = PostCollator()

    assert trainer.supervised_pair_mask(batch).tolist() == [True, False]


def test_dpo_loss_excludes_pairs_without_supervised_tokens(monkeypatch):
    """An unsupervised pair must not dilute the loss mean or reward_accuracy."""
    import veomni.trainer.text_dpo_trainer as dpo_trainer

    monkeypatch.setattr(dpo_trainer, "get_parallel_state", lambda: _fake_ps(sp_enabled=False))
    monkeypatch.setattr(dpo_trainer, "use_parallel_state", lambda _: nullcontext())

    reference_model = types.SimpleNamespace(parallel_state=object())
    policy_model = types.SimpleNamespace(parallel_state=object())
    policy_chosen = torch.tensor([1.0, 0.0], requires_grad=True)
    policy_rejected = torch.tensor([0.5, 0.0], requires_grad=True)
    reference_chosen = torch.tensor([0.2, 0.2])
    reference_rejected = torch.tensor([0.1, 0.1])

    trainer = dpo_trainer.TextDPOTrainer.__new__(dpo_trainer.TextDPOTrainer)
    trainer.base = types.SimpleNamespace(
        args=types.SimpleNamespace(
            train=types.SimpleNamespace(enable_batch_invariant_mode=False),
            dpo_config=types.SimpleNamespace(
                beta=0.1,
                label_smoothing=0.0,
                loss_type="sigmoid",
                reference_free=False,
            ),
        ),
        model_fwd_context=nullcontext(),
        model_bwd_context=nullcontext(),
        preforward=lambda micro_batch: micro_batch,
    )
    trainer.policy_model = policy_model
    trainer.reference_model = reference_model

    def concatenated_forward(model, micro_batch):
        if model is reference_model:
            return reference_chosen, reference_rejected
        return policy_chosen, policy_rejected

    trainer.concatenated_forward = concatenated_forward
    micro_batch = {
        "labels": torch.tensor([[1, 2, 3, 4, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]]),
        "cu_seq_lens_q": torch.tensor([0, 2, 4, 6, 8]),
    }

    loss, loss_dict = dpo_trainer.TextDPOTrainer.forward_backward_step(trainer, micro_batch)

    expected_losses, expected_chosen_rewards, expected_rejected_rewards = dpo_trainer.TextDPOTrainer.dpo_loss(
        policy_chosen[:1], policy_rejected[:1], reference_chosen[:1], reference_rejected[:1], beta=0.1
    )
    torch.testing.assert_close(loss, expected_losses.mean())
    torch.testing.assert_close(loss_dict["dpo_loss"], expected_losses.mean())
    torch.testing.assert_close(loss_dict["chosen_rewards"], expected_chosen_rewards.mean())
    torch.testing.assert_close(loss_dict["rejected_rewards"], expected_rejected_rewards.mean())
    torch.testing.assert_close(
        loss_dict["reward_accuracy"], (expected_chosen_rewards > expected_rejected_rewards).float().mean()
    )
    assert policy_chosen.grad is not None


def _dpo_policy_model():
    return types.SimpleNamespace(
        parallel_state=object(),
        clip_grad_norm=lambda: 0.0,
        optimizer=types.SimpleNamespace(step=lambda: None, zero_grad=lambda: None),
        lr_scheduler=types.SimpleNamespace(step=lambda: None),
    )


def _bare_dpo_trainer(*, policy_model, reference_model, on_step_end):
    """Minimal ``TextDPOTrainer`` that can run ``train_step`` without models or a mesh."""
    from veomni.trainer import text_dpo_trainer as dpo_trainer

    trainer = dpo_trainer.TextDPOTrainer.__new__(dpo_trainer.TextDPOTrainer)
    trainer.base = types.SimpleNamespace(
        args=types.SimpleNamespace(
            train=types.SimpleNamespace(enable_batch_invariant_mode=False),
            dpo_config=types.SimpleNamespace(
                beta=0.1,
                label_smoothing=0.0,
                loss_type="sigmoid",
                reference_free=False,
            ),
        ),
        model_fwd_context=nullcontext(),
        model_bwd_context=nullcontext(),
        preforward=lambda micro_batch: micro_batch,
        _reset_async_activation_offload_if_enabled=lambda model: None,
        sync_before_train_step=lambda: None,
        model_reshard=lambda *args: None,
        _configure_hsdp_allreduce=lambda *args: None,
    )
    trainer.policy_model = policy_model
    trainer.reference_model = reference_model
    trainer.state = types.SimpleNamespace(global_step=0)
    trainer.on_step_begin = lambda micro_batches=None: None
    trainer.on_step_end = on_step_end
    return trainer


def test_dpo_train_step_normalizes_supervised_pairs_across_micro_batches(monkeypatch):
    """Every retained pair weighs the same across the step; masked ones add nothing."""
    import veomni.trainer.text_dpo_trainer as dpo_trainer

    monkeypatch.setattr(dpo_trainer, "get_parallel_state", lambda: _fake_ps(sp_enabled=False))
    monkeypatch.setattr(dpo_trainer, "use_parallel_state", lambda _: nullcontext())

    reference_model = types.SimpleNamespace(parallel_state=object())
    # One (chosen, rejected) log-prob pair per micro batch; the second micro batch
    # also carries the fully masked pair.
    policy_logps = [
        (torch.tensor([1.0], requires_grad=True), torch.tensor([0.5], requires_grad=True)),
        (torch.tensor([0.7, 0.0], requires_grad=True), torch.tensor([0.2, 0.0], requires_grad=True)),
        (torch.tensor([0.0], requires_grad=True), torch.tensor([0.0], requires_grad=True)),
    ]
    reference_logps = [
        (torch.tensor([0.2]), torch.tensor([0.1])),
        (torch.tensor([0.1, 0.05]), torch.tensor([0.05, 0.05])),
        (torch.tensor([0.0]), torch.tensor([0.0])),
    ]

    step_end = {}
    trainer = _bare_dpo_trainer(
        policy_model=_dpo_policy_model(), reference_model=reference_model, on_step_end=step_end.update
    )

    micro_batches = [
        # One supervised pair.
        {"labels": torch.tensor([[1, 2, 3, 4]]), "cu_seq_lens_q": torch.tensor([0, 2, 4])},
        # One supervised pair and one pair that lost every supervised token.
        {
            "labels": torch.tensor([[5, 6, 7, 8, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]]),
            "cu_seq_lens_q": torch.tensor([0, 2, 4, 6, 8]),
        },
        # Fully masked micro batch.
        {"labels": torch.tensor([[IGNORE_INDEX] * 4]), "cu_seq_lens_q": torch.tensor([0, 2, 4])},
    ]
    index_by_id = {id(micro_batch): index for index, micro_batch in enumerate(micro_batches)}

    def concatenated_forward(model, micro_batch):
        chosen, rejected = (reference_logps if model is reference_model else policy_logps)[
            index_by_id[id(micro_batch)]
        ]
        return chosen, rejected

    trainer.concatenated_forward = concatenated_forward

    dpo_trainer.TextDPOTrainer.train_step(trainer, iter([micro_batches]))

    # The step divisors must not leak into a later standalone forward pass.
    assert trainer.step_pair_denom is None
    assert trainer.step_backward_denom is None
    expected_chosen = torch.tensor([1.0, 0.7], requires_grad=True)
    expected_rejected = torch.tensor([0.5, 0.2], requires_grad=True)
    expected_losses, expected_chosen_rewards, expected_rejected_rewards = dpo_trainer.TextDPOTrainer.dpo_loss(
        expected_chosen, expected_rejected, torch.tensor([0.2, 0.1]), torch.tensor([0.1, 0.05]), beta=0.1
    )
    # Backward is the global mean over the retained pairs of the step.
    expected_losses.mean().backward()

    torch.testing.assert_close(torch.tensor(step_end["loss"]), expected_losses.mean().detach())
    torch.testing.assert_close(
        torch.tensor(step_end["loss_dict"]["reward_accuracy"]),
        (expected_chosen_rewards > expected_rejected_rewards).float().mean(),
    )
    # Both retained pairs carry the same weight, wherever their micro batch sits.
    torch.testing.assert_close(policy_logps[0][0].grad, expected_chosen.grad[:1])
    torch.testing.assert_close(policy_logps[1][0].grad[:1], expected_chosen.grad[1:])
    torch.testing.assert_close(policy_logps[0][1].grad, expected_rejected.grad[:1])
    torch.testing.assert_close(policy_logps[1][1].grad[:1], expected_rejected.grad[1:])
    # The masked pair and the fully masked micro batch contribute nothing.
    torch.testing.assert_close(policy_logps[1][0].grad[1:], torch.zeros(1))
    torch.testing.assert_close(policy_logps[2][0].grad, torch.zeros(1))


def test_dpo_train_step_normalizes_supervised_pairs_across_data_parallel_ranks(monkeypatch):
    """A rank that retains fewer pairs must not up-weight them."""
    import veomni.trainer.text_dpo_trainer as dpo_trainer

    dp_group = object()
    parallel_state = types.SimpleNamespace(sp_enabled=False, sp_size=1, sp_rank=0, dp_size=2, dp_group=dp_group)
    monkeypatch.setattr(dpo_trainer, "get_parallel_state", lambda: parallel_state)
    monkeypatch.setattr(dpo_trainer, "use_parallel_state", lambda _: nullcontext())
    monkeypatch.setattr(
        dpo_trainer, "dist", types.SimpleNamespace(is_available=lambda: True, is_initialized=lambda: True)
    )
    reductions = []

    def fake_all_reduce(value, op="mean", group=None):
        reductions.append((value, op, group))
        # The other rank retains a single pair.
        return value + 1

    monkeypatch.setattr(dpo_trainer, "all_reduce", fake_all_reduce)

    reference_model = types.SimpleNamespace(parallel_state=object())
    policy_chosen = torch.tensor([1.0, 0.7, 0.0], requires_grad=True)
    policy_rejected = torch.tensor([0.5, 0.2, 0.0], requires_grad=True)
    reference_chosen = torch.tensor([0.2, 0.1, 0.0])
    reference_rejected = torch.tensor([0.1, 0.05, 0.0])

    step_end = {}
    trainer = _bare_dpo_trainer(
        policy_model=_dpo_policy_model(), reference_model=reference_model, on_step_end=step_end.update
    )
    trainer.concatenated_forward = lambda model, micro_batch: (
        (reference_chosen, reference_rejected) if model is reference_model else (policy_chosen, policy_rejected)
    )
    # Two supervised pairs and one pair that lost every supervised token.
    micro_batch = {
        "labels": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]]),
        "cu_seq_lens_q": torch.tensor([0, 2, 4, 6, 8, 10, 12]),
    }

    dpo_trainer.TextDPOTrainer.train_step(trainer, iter([[micro_batch]]))

    # Two retained pairs here plus one on the other rank: after the data-parallel
    # gradient average every retained pair weighs 1 / 3.
    assert reductions == [(2, "sum", dp_group)]
    expected_chosen = torch.tensor([1.0, 0.7], requires_grad=True)
    expected_rejected = torch.tensor([0.5, 0.2], requires_grad=True)
    expected_losses, _, _ = dpo_trainer.TextDPOTrainer.dpo_loss(
        expected_chosen, expected_rejected, reference_chosen[:2], reference_rejected[:2], beta=0.1
    )
    (2 / 3 * expected_losses.sum()).backward()

    torch.testing.assert_close(torch.tensor(step_end["loss"]), 2 / 3 * expected_losses.sum().detach())
    torch.testing.assert_close(policy_chosen.grad[:2], expected_chosen.grad)
    torch.testing.assert_close(policy_rejected.grad[:2], expected_rejected.grad)
    torch.testing.assert_close(policy_chosen.grad[2:], torch.zeros(1))


def test_dpo_train_step_skips_optimizer_when_global_pairs_are_zero(monkeypatch):
    """A globally signal-free step must not let weight decay/momentum change the policy."""
    import veomni.trainer.text_dpo_trainer as dpo_trainer

    monkeypatch.setattr(dpo_trainer, "get_parallel_state", lambda: _fake_ps(sp_enabled=False))
    monkeypatch.setattr(dpo_trainer, "use_parallel_state", lambda _: nullcontext())
    calls = []
    policy_model = types.SimpleNamespace(
        parallel_state=object(),
        clip_grad_norm=lambda: 0.0,
        optimizer=types.SimpleNamespace(step=lambda: calls.append("opt"), zero_grad=lambda: calls.append("zero")),
        lr_scheduler=types.SimpleNamespace(step=lambda: calls.append("sched")),
    )
    reference_model = types.SimpleNamespace(parallel_state=object())
    policy_chosen = torch.tensor([0.0], requires_grad=True)
    policy_rejected = torch.tensor([0.0], requires_grad=True)

    trainer = _bare_dpo_trainer(
        policy_model=policy_model, reference_model=reference_model, on_step_end=lambda **kwargs: None
    )
    trainer.concatenated_forward = lambda model, micro_batch: (
        (torch.tensor([0.2]), torch.tensor([0.1])) if model is reference_model else (policy_chosen, policy_rejected)
    )
    micro_batch = {
        "labels": torch.tensor([[IGNORE_INDEX] * 4]),
        "cu_seq_lens_q": torch.tensor([0, 2, 4]),
    }

    dpo_trainer.TextDPOTrainer.train_step(trainer, iter([[micro_batch]]))

    assert calls == ["zero"]


def test_dpo_train_step_steps_when_only_another_rank_has_pairs(monkeypatch):
    """A rank with local zero pairs still updates if the global sum is nonzero."""
    import veomni.trainer.text_dpo_trainer as dpo_trainer

    dp_group = object()
    parallel_state = types.SimpleNamespace(sp_enabled=False, sp_size=1, sp_rank=0, dp_size=2, dp_group=dp_group)
    monkeypatch.setattr(dpo_trainer, "get_parallel_state", lambda: parallel_state)
    monkeypatch.setattr(dpo_trainer, "use_parallel_state", lambda _: nullcontext())
    monkeypatch.setattr(
        dpo_trainer, "dist", types.SimpleNamespace(is_available=lambda: True, is_initialized=lambda: True)
    )
    monkeypatch.setattr(dpo_trainer, "all_reduce", lambda value, op="mean", group=None: value + 1)
    calls = []
    policy_model = types.SimpleNamespace(
        parallel_state=object(),
        clip_grad_norm=lambda: 0.0,
        optimizer=types.SimpleNamespace(step=lambda: calls.append("opt"), zero_grad=lambda: calls.append("zero")),
        lr_scheduler=types.SimpleNamespace(step=lambda: calls.append("sched")),
    )
    reference_model = types.SimpleNamespace(parallel_state=object())
    policy_chosen = torch.tensor([0.0], requires_grad=True)
    policy_rejected = torch.tensor([0.0], requires_grad=True)

    trainer = _bare_dpo_trainer(
        policy_model=policy_model, reference_model=reference_model, on_step_end=lambda **kwargs: None
    )
    trainer.concatenated_forward = lambda model, micro_batch: (
        (torch.tensor([0.2]), torch.tensor([0.1])) if model is reference_model else (policy_chosen, policy_rejected)
    )
    micro_batch = {
        "labels": torch.tensor([[IGNORE_INDEX] * 4]),
        "cu_seq_lens_q": torch.tensor([0, 2, 4]),
    }

    dpo_trainer.TextDPOTrainer.train_step(trainer, iter([[micro_batch]]))

    assert calls == ["opt", "sched", "zero"]


def test_dpo_train_step_metering_keeps_trailing_one_token_segment(monkeypatch):
    """The DPO step marks an unpadded batch with an explicit zero tail for the meter."""
    import veomni.trainer.text_dpo_trainer as dpo_trainer
    from veomni.utils import helper

    monkeypatch.setattr(dpo_trainer, "get_parallel_state", lambda: _fake_ps(sp_enabled=False))
    monkeypatch.setattr(dpo_trainer, "use_parallel_state", lambda _: nullcontext())
    seen_batches = []
    trainer = _bare_dpo_trainer(
        policy_model=_dpo_policy_model(),
        reference_model=types.SimpleNamespace(parallel_state=object()),
        on_step_end=lambda **kwargs: None,
    )
    trainer.on_step_begin = lambda micro_batches=None: seen_batches.extend(micro_batches)
    policy_chosen = torch.zeros(3, requires_grad=True)
    policy_rejected = torch.zeros(3, requires_grad=True)
    trainer.concatenated_forward = lambda model, micro_batch: (
        (torch.tensor([0.2, 0.1, 0.0]), torch.tensor([0.1, 0.05, 0.0]))
        if model is trainer.reference_model
        else (policy_chosen, policy_rejected)
    )
    micro_batch = {
        "labels": torch.arange(1, 13).unsqueeze(0),
        "cu_seq_lens_q": torch.tensor([0, 2, 4, 6, 8, 11, 12]),
    }

    dpo_trainer.TextDPOTrainer.train_step(trainer, iter([[micro_batch]]))

    assert int(seen_batches[0]["tail_padding_length"]) == 0
    assert helper._compute_seqlens(seen_batches[0]) == [2, 2, 2, 2, 3, 1]


def test_dpo_main_collator_sp_enabled(monkeypatch):
    """MainCollator packs and SP-slices flat DPO samples."""
    import veomni.data.data_collator as m

    monkeypatch.setattr(m, "get_parallel_state", lambda: _fake_ps(sp_enabled=True, sp_size=2, sp_rank=0))

    batch = m.MainCollator()([_make_flat_dpo_sample([1, 2, 3, 4], [5, 6, 7, 8])])
    assert batch["input_ids"].view(-1).shape[0] == 4  # 8 tokens / sp_size=2
