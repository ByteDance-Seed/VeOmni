# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for `DiffusionGemmaChatTemplate` inside `diffusion_gemma_text_encoder`."""

import pytest

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder.processing import DiffusionGemmaChatTemplate
from veomni.utils.constants import IGNORE_INDEX


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _StubTokenizer:
    """Renders `<|turn>{role}\\n{content}<turn|>\\n` turns, one id per whitespace token."""

    chat_template = "{# stub #}"
    markers = {"<|turn>": 105, "<turn|>": 106, "\n": 107}
    _vocab: dict = {}
    bos_token = "<bos>"
    bos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        ids = [ord(char) for char in text]
        return ([2] if add_special_tokens else []) + ids

    def __init__(self, append_only: bool = True):
        self.append_only = append_only

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, return_dict=True, **kwargs):
        del tokenize, return_dict, kwargs
        ids = []
        for message in messages:
            role = "model" if message["role"] == "assistant" else message["role"]
            ids += [self.markers["<|turn>"], self._word(role), self.markers["\n"]]
            ids += [self._word(word) for word in message["content"].split()]
            ids += [self.markers["<turn|>"], self.markers["\n"]]
        if add_generation_prompt:
            ids += [self.markers["<|turn>"], self._word("model"), self.markers["\n"]]
        if not self.append_only and not add_generation_prompt:
            ids = ids[::-1]
        return {"input_ids": ids}

    @classmethod
    def _word(cls, word: str) -> int:
        return cls._vocab.setdefault(word, 1000 + len(cls._vocab))


def _template(**kwargs):
    return DiffusionGemmaChatTemplate(_StubTokenizer(**kwargs))


def _supervised(encoded):
    return [i for i, label in zip(encoded["input_ids"], encoded["labels"]) if label != IGNORE_INDEX]


def test_only_the_assistant_turns_are_supervised():
    encoded = _template().encode_messages(
        [
            {"role": "user", "content": "u one"},
            {"role": "assistant", "content": "a one"},
        ]
    )
    tokenizer = _StubTokenizer()
    assert _supervised(encoded) == [
        tokenizer._word("a"),
        tokenizer._word("one"),
        tokenizer.markers["<turn|>"],
        tokenizer.markers["\n"],
    ]


def test_the_turn_terminator_is_supervised_so_the_model_learns_to_stop():
    encoded = _template().encode_messages([{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}])
    assert _StubTokenizer.markers["<turn|>"] in _supervised(encoded)


def test_every_assistant_turn_of_a_multi_turn_conversation_is_supervised():
    encoded = _template().encode_messages(
        [
            {"role": "user", "content": "u one"},
            {"role": "assistant", "content": "a one"},
            {"role": "user", "content": "u two"},
            {"role": "assistant", "content": "a two"},
        ]
    )
    tokenizer = _StubTokenizer()
    supervised = _supervised(encoded)
    assert tokenizer._word("a") in supervised
    assert tokenizer._word("one") in supervised
    assert tokenizer._word("two") in supervised
    assert tokenizer._word("u") not in supervised


def test_labels_repeat_the_input_at_supervised_positions():
    encoded = _template().encode_messages(
        [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a b c"}]
    )
    assert all(label in (IGNORE_INDEX, token) for token, label in zip(encoded["input_ids"], encoded["labels"]))
    assert len(encoded["labels"]) == len(encoded["input_ids"]) == len(encoded["attention_mask"])


def test_a_system_prompt_is_not_supervised():
    encoded = _template().encode_messages(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
        ]
    )
    assert _StubTokenizer()._word("sys") not in _supervised(encoded)


def test_an_explicit_loss_mask_overrides_the_role_default():
    encoded = _template().encode_messages(
        [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a", "loss_mask": 0},
        ]
    )
    assert _supervised(encoded) == []


def test_a_template_that_rewrites_earlier_turns_is_rejected():
    with pytest.raises(ValueError, match="not append-only"):
        _template(append_only=False).encode_messages(
            [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
        )


def test_a_tokenizer_without_a_template_is_rejected():
    tokenizer = _StubTokenizer()
    tokenizer.chat_template = None
    with pytest.raises(ValueError, match="no chat template of its own"):
        DiffusionGemmaChatTemplate(tokenizer).encode_messages([{"role": "user", "content": "u"}])


def test_truncation_keeps_the_end_of_the_conversation():
    encoded = _template().encode_messages(
        [{"role": "user", "content": "u " * 20}, {"role": "assistant", "content": "a"}], max_seq_len=4
    )
    assert len(encoded["input_ids"]) == 4
    assert len(encoded["labels"]) == 4
    assert _StubTokenizer().markers["<turn|>"] in encoded["input_ids"]


def test_the_exported_jinja_is_the_tokenizers_own():
    assert _template().get_jinja_template() == _StubTokenizer.chat_template


def test_the_role_header_is_not_supervised():
    messages = [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
    model_word = _StubTokenizer._word("model")
    assert model_word not in _supervised(_template().encode_messages(messages))
