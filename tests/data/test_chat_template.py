from types import SimpleNamespace

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.chat_template import (
    CHAT_TEMPLATE_REGISTRY,
    GptOssTokenizerTemplate,
    MultimodalChatTemplate,
    Qwen2VLChatTemplate,
    Qwen3VLChatTemplate,
    TokenizerTemplate,
    add_mtp_labels,
    build_chat_template,
)
from veomni.utils.constants import IGNORE_INDEX, TYPE2INDEX


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _PrefixStableTokenizer:
    chat_template = "{{ messages }}"
    unk_token_id = -1

    def convert_tokens_to_ids(self, token):
        return {"<|return|>": 51, "<|end|>": 50}.get(token, self.unk_token_id)

    def apply_chat_template(self, messages, **kwargs):
        role_ids = {"system": 1, "user": 2, "assistant": 3, "tool": 4}
        input_ids = [99]
        for message in messages:
            input_ids.extend([role_ids[message["role"]], *message["content"]])
        return {"input_ids": input_ids}


def test_tokenizer_template_masks_non_assistant_turns_and_truncates():
    template = TokenizerTemplate(_PrefixStableTokenizer())
    messages = [
        {"role": "user", "content": [10, 11]},
        {"role": "assistant", "content": [20, 21]},
    ]

    encoded = template.encode_messages(messages, max_seq_len=4)

    assert encoded == {
        "input_ids": [11, 3, 20, 21],
        "attention_mask": [1, 1, 1, 1],
        "labels": [IGNORE_INDEX, 3, 20, 21],
    }


def test_add_mtp_labels_builds_each_depth_before_packing():
    feature = {"labels": torch.tensor([10, 11, 12, 13, 14])}

    add_mtp_labels(feature, num_depths=3)

    expected = torch.tensor(
        [
            [12, 13, 14, IGNORE_INDEX, IGNORE_INDEX],
            [13, 14, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX],
            [14, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX],
        ]
    )
    assert torch.equal(feature["mtp_labels"], expected)


def test_tokenizer_template_does_not_emit_mtp_labels():
    template = TokenizerTemplate(_PrefixStableTokenizer())
    encoded = template.encode_messages(
        [{"role": "user", "content": [10, 11]}, {"role": "assistant", "content": [20, 21]}],
        max_seq_len=4,
    )
    assert "mtp_labels" not in encoded


def test_gpt_oss_tokenizer_template_supports_terminal_token_rewrite():
    class TerminalRewritingTokenizer(_PrefixStableTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            encoded = super().apply_chat_template(messages, **kwargs)
            # GPT-OSS renders a terminal assistant turn with <|return|>, then
            # changes it to <|end|> when another turn follows.
            for index, message in enumerate(messages[:-1]):
                if message["role"] == "assistant":
                    encoded["input_ids"][index * 2 + 2] = 50
            if messages[-1]["role"] == "assistant":
                encoded["input_ids"][-1] = 51
            return encoded

    template = GptOssTokenizerTemplate(TerminalRewritingTokenizer())
    encoded = template.encode_messages(
        [
            {"role": "user", "content": [10]},
            {"role": "assistant", "content": [20]},
            {"role": "user", "content": [30]},
        ]
    )

    assert encoded == {
        "input_ids": [99, 2, 10, 3, 50, 2, 30],
        "attention_mask": [1, 1, 1, 1, 1, 1, 1],
        "labels": [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 3, 50, IGNORE_INDEX, IGNORE_INDEX],
    }


def test_tokenizer_template_rejects_structural_prefix_rewrite():
    class StructurallyRewritingTokenizer(_PrefixStableTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            encoded = super().apply_chat_template(messages, **kwargs)
            if len(messages) > 1:
                encoded["input_ids"].insert(1, 77)
            return encoded

    template = TokenizerTemplate(StructurallyRewritingTokenizer())

    with pytest.raises(ValueError, match="structurally rewrote"):
        template.encode_messages(
            [
                {"role": "user", "content": [10]},
                {"role": "assistant", "content": [20]},
            ]
        )


def test_tokenizer_template_rejects_terminal_rewrite():
    class TerminalRewritingTokenizer(_PrefixStableTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            if len(messages) == 1:
                return {"input_ids": [99, 3, 51]}
            return {"input_ids": [99, 3, 50, 2, 30]}

    template = TokenizerTemplate(TerminalRewritingTokenizer())

    with pytest.raises(ValueError, match="prefix-stable"):
        template.encode_messages(
            [
                {"role": "assistant", "content": [20]},
                {"role": "user", "content": [30]},
            ]
        )


@pytest.mark.parametrize("inserted_tokens", [[], [77]])
def test_gpt_oss_tokenizer_template_rejects_insertion_at_terminal_boundary(inserted_tokens):
    class BoundaryInsertionTokenizer(_PrefixStableTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            if len(messages) == 1:
                return {"input_ids": [99, 3, 51]}
            # An inserted <|end|> can look like a terminal replacement when
            # only absolute positions are compared, but the old terminal is
            # displaced instead of replaced.
            return {"input_ids": [99, 3, 50, *inserted_tokens, 51, 2, 30]}

    template = GptOssTokenizerTemplate(BoundaryInsertionTokenizer())

    with pytest.raises(ValueError, match="structurally rewrote"):
        template.encode_messages(
            [
                {"role": "assistant", "content": [20]},
                {"role": "user", "content": [30]},
            ]
        )


class _VisionTokenizer:
    """Minimal stand-in for a Qwen-VL tokenizer, enough to construct a template."""

    pad_token_id = 0

    def convert_tokens_to_ids(self, token):
        return {"<|image_pad|>": 1, "<|video_pad|>": 2, "<|vision_start|>": 3, "<|vision_end|>": 4}[token]

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 97 for c in text]


def test_qwen2_5vl_is_an_alias_of_qwen2vl():
    # The two names must share one class; a copy would let the two drift apart.
    assert CHAT_TEMPLATE_REGISTRY["qwen2_5vl"] is CHAT_TEMPLATE_REGISTRY["qwen2vl"]
    assert CHAT_TEMPLATE_REGISTRY["qwen2vl"] is Qwen2VLChatTemplate


@pytest.mark.parametrize(
    "template_name, is_multimodal",
    [
        ("chatml", False),
        ("default", False),
        ("gpt_oss", False),
        ("llama2", False),
        ("tokenizer", False),
        ("qwen2vl", True),
        ("qwen2_5vl", True),
        ("qwen3vl", True),
        ("glm5_next", True),
        ("glm5_next_text", False),
    ],
)
def test_one_registry_holds_both_template_kinds(template_name, is_multimodal):
    template_cls = CHAT_TEMPLATE_REGISTRY[template_name]
    assert issubclass(template_cls, MultimodalChatTemplate) is is_multimodal


def test_build_chat_template_builds_both_kinds():
    # One build function covers both, taking whatever the caller's modality has:
    # the VLM trainer holds a processor, the text trainers only a tokenizer.
    multimodal = build_chat_template("qwen3vl", _Processor(_VisionTokenizer()))
    assert isinstance(multimodal, MultimodalChatTemplate)
    assert multimodal.tokenizer is multimodal.processor.tokenizer

    assert not isinstance(build_chat_template("chatml", _VisionTokenizer()), MultimodalChatTemplate)


@pytest.mark.parametrize(
    "template_name, tokenizer_cls",
    [("chatml", _VisionTokenizer), ("qwen3_5", _VisionTokenizer), ("gpt_oss", _PrefixStableTokenizer)],
)
def test_a_text_template_built_from_a_processor_encodes_through_its_tokenizer(template_name, tokenizer_cls):
    # The runtime passes the processor whenever the checkpoint ships one.
    tokenizer = tokenizer_cls()
    template = build_chat_template(template_name, _Processor(tokenizer))

    assert not isinstance(template, MultimodalChatTemplate)
    assert template.tokenizer is tokenizer


def test_build_chat_template_still_rejects_unknown_names():
    with pytest.raises(ValueError, match="Unknown ChatTemplate name"):
        build_chat_template("no_such_template", _VisionTokenizer())


@pytest.mark.parametrize("template_name", ["qwen2vl", "qwen3vl"])
def test_qwen_vl_rejects_pads_that_collide_with_unk(template_name):
    # A tokenizer missing the pads answers with its unk id, so the remap would
    # rewrite every unk in the batch into a modality sentinel -- marking
    # positions that hold no pixels, whether or not the sample carries any.
    class _PadlessTokenizer(_VisionTokenizer):
        unk_token_id = 7

        def convert_tokens_to_ids(self, token):
            return {"<|vision_start|>": 3, "<|vision_end|>": 4}.get(token, self.unk_token_id)

    with pytest.raises(ValueError, match=r"requires the <\|image_pad\|> and <\|video_pad\|> tokenizer tokens"):
        build_chat_template(template_name, _Processor(_PadlessTokenizer()))


def _render_fake_glm_chat_template(messages, *, add_generation_prompt):
    """Mirror the released GLM jinja for the simple user/assistant path under test."""
    rendered = "[gMASK]<sop><|system|>Reasoning Effort: Max"
    for message in messages:
        role = message["role"]
        content = message["content"]
        if role == "system":
            rendered += f"<|system|>{content}"
        elif role == "user":
            rendered += f"<|user|>{content}"
        elif role == "assistant":
            rendered += "<|assistant|><think></think>"
            if content:
                rendered += content
        else:
            raise ValueError(f"unsupported role {role!r}")
    if add_generation_prompt:
        rendered += "<|assistant|><think>"
    return rendered


class _Glm5NextSpecialTokenizer:
    """Minimal tokenizer with GLM multimodal pads and native turn markers."""

    unk_token_id = -1
    eos_token = "<|endoftext|>"
    eos_token_id = 40
    chat_template = "{{ glm5_next native }}"
    _SPECIALS = {
        "<|begin_of_image|>": 12,
        "<|end_of_image|>": 13,
        "<|begin_of_video|>": 14,
        "<|end_of_video|>": 15,
        "<|assistant|>": 22,
        "<|system|>": 20,
        "<|user|>": 21,
        "<|image|>": 10,
        "<|video|>": 11,
        "[gMASK]": 30,
        "<sop>": 31,
        "<think>": 32,
        "</think>": 33,
        "<|endoftext|>": 40,
        "<|im_start|>": 5,
        "<|im_end|>": 6,
    }

    def convert_tokens_to_ids(self, token):
        return self._SPECIALS.get(token, self.unk_token_id)

    def encode(self, text, add_special_tokens=False):
        ids, position = [], 0
        while position < len(text):
            for token, token_id in self._SPECIALS.items():
                if text.startswith(token, position):
                    ids.append(token_id)
                    position += len(token)
                    break
            else:
                ids.append(ord(text[position]) + 1000)
                position += 1
        return ids

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is False
        return _render_fake_glm_chat_template(messages, add_generation_prompt=add_generation_prompt)


class _Glm5NextNativeProcessor:
    """Processor stub that renders through a GLM-shaped fake chat template."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is False
        return _render_fake_glm_chat_template(messages, add_generation_prompt=add_generation_prompt)


def test_glm5_next_template_emits_distinct_image_and_video_masks():
    template = build_chat_template("glm5_next", _Glm5NextNativeProcessor(_Glm5NextSpecialTokenizer()))
    encoded = template.encode_messages(
        [
            ("user", ("image", None), ("text", "see"), ("video", None)),
            ("assistant", ("text", "ok")),
        ],
        {"image": [2], "video": [3]},
    )
    input_ids = encoded["input_ids"]
    image_slots = int((input_ids == TYPE2INDEX["input"]["image"]).sum())
    video_slots = int((input_ids == TYPE2INDEX["input"]["video"]).sum())
    assert image_slots == 2
    assert video_slots == 3


def test_glm5_next_template_matches_native_prefix_and_supervises_stop():
    tokenizer = _Glm5NextSpecialTokenizer()
    template = build_chat_template("glm5_next", _Glm5NextNativeProcessor(tokenizer))
    encoded = template.encode_messages(
        [
            ("user", ("text", "hi")),
            ("assistant", ("text", "yo")),
        ],
        {},
    )
    input_ids = encoded["input_ids"].tolist()
    labels = encoded["labels"].tolist()
    expected_messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    expected_ids = tokenizer.encode(
        _render_fake_glm_chat_template(expected_messages, add_generation_prompt=False),
        add_special_tokens=False,
    ) + [tokenizer.eos_token_id]
    prompt_ids = tokenizer.encode(
        _render_fake_glm_chat_template(expected_messages[:1], add_generation_prompt=True),
        add_special_tokens=False,
    )
    assert input_ids == expected_ids
    assert input_ids[:2] == [tokenizer._SPECIALS["[gMASK]"], tokenizer._SPECIALS["<sop>"]]
    assert tokenizer._SPECIALS["<think>"] in input_ids
    assert tokenizer._SPECIALS["</think>"] in input_ids
    assert tokenizer._SPECIALS["<|im_start|>"] not in input_ids
    assert labels[: len(prompt_ids)] == [IGNORE_INDEX] * len(prompt_ids)
    assert labels[len(prompt_ids) :] == expected_ids[len(prompt_ids) :]
    assert labels[-1] == tokenizer.eos_token_id
    yo_id = tokenizer.encode("yo", add_special_tokens=False)[0]
    assert yo_id in labels


def test_glm5_next_text_template_matches_native_prefix_and_supervises_stop():
    tokenizer = _Glm5NextSpecialTokenizer()
    template = build_chat_template("glm5_next_text", tokenizer)
    assert not isinstance(template, MultimodalChatTemplate)
    encoded = template.encode_messages(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo"},
        ],
        max_seq_len=8192,
    )
    input_ids = encoded["input_ids"]
    labels = encoded["labels"]
    assert isinstance(input_ids, list)
    assert isinstance(labels, list)
    expected_messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    expected_ids = tokenizer.encode(
        _render_fake_glm_chat_template(expected_messages, add_generation_prompt=False),
        add_special_tokens=False,
    ) + [tokenizer.eos_token_id]
    prompt_ids = tokenizer.encode(
        _render_fake_glm_chat_template(expected_messages[:1], add_generation_prompt=True),
        add_special_tokens=False,
    )
    assert input_ids == expected_ids
    assert input_ids[:2] == [tokenizer._SPECIALS["[gMASK]"], tokenizer._SPECIALS["<sop>"]]
    assert tokenizer._SPECIALS["<|im_start|>"] not in input_ids
    assert labels[: len(prompt_ids)] == [IGNORE_INDEX] * len(prompt_ids)
    assert labels[len(prompt_ids) :] == expected_ids[len(prompt_ids) :]
    assert labels[-1] == tokenizer.eos_token_id


def test_glm5_next_text_template_built_from_processor_uses_tokenizer():
    tokenizer = _Glm5NextSpecialTokenizer()
    template = build_chat_template("glm5_next_text", _Glm5NextNativeProcessor(tokenizer))
    assert template.tokenizer is tokenizer
    encoded = template.encode_messages([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}])
    assert encoded["input_ids"][0] == tokenizer._SPECIALS["[gMASK]"]


def test_glm5_next_text_template_preserves_explicit_loss_mask():
    tokenizer = _Glm5NextSpecialTokenizer()
    template = build_chat_template("glm5_next_text", tokenizer)
    encoded = template.encode_messages(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "skip", "loss_mask": 0},
            {"role": "user", "content": "again"},
            {"role": "assistant", "content": "keep", "loss_mask": 1},
        ],
        max_seq_len=8192,
    )
    input_ids = encoded["input_ids"]
    labels = encoded["labels"]
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "skip"},
        {"role": "user", "content": "again"},
        {"role": "assistant", "content": "keep"},
    ]
    second_prompt_len = len(
        tokenizer.encode(
            _render_fake_glm_chat_template(messages[:3], add_generation_prompt=True),
            add_special_tokens=False,
        )
    )
    expected_ids = tokenizer.encode(
        _render_fake_glm_chat_template(messages, add_generation_prompt=False),
        add_special_tokens=False,
    ) + [tokenizer.eos_token_id]
    assert input_ids == expected_ids
    # Masked assistant turn (and everything before the final supervised span) is ignored.
    assert labels[:second_prompt_len] == [IGNORE_INDEX] * second_prompt_len
    skip_id = tokenizer.encode("skip", add_special_tokens=False)[0]
    keep_id = tokenizer.encode("keep", add_special_tokens=False)[0]
    assert skip_id not in labels
    assert keep_id in labels[second_prompt_len:]
    assert labels[-1] == tokenizer.eos_token_id
    # Final EOS is also ignored when the last assistant turn is masked.
    masked_last = template.encode_messages(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "bye", "loss_mask": 0},
        ],
        max_seq_len=8192,
    )
    assert masked_last["input_ids"][-1] == tokenizer.eos_token_id
    assert masked_last["labels"][-1] == IGNORE_INDEX
    assert all(label == IGNORE_INDEX for label in masked_last["labels"])


def test_glm5_next_template_appends_eos_only_after_final_assistant():
    tokenizer = _Glm5NextSpecialTokenizer()
    template = build_chat_template("glm5_next", _Glm5NextNativeProcessor(tokenizer))
    encoded = template.encode_messages(
        [
            ("user", ("text", "hi")),
            ("assistant", ("text", "one")),
            ("user", ("text", "again")),
            ("assistant", ("text", "two")),
        ],
        {},
    )
    input_ids = encoded["input_ids"].tolist()
    labels = encoded["labels"].tolist()
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "one"},
        {"role": "user", "content": "again"},
        {"role": "assistant", "content": "two"},
    ]
    # Mid-turn native history has no eos between assistant "one" and user "again".
    native_ids = tokenizer.encode(
        _render_fake_glm_chat_template(messages, add_generation_prompt=False),
        add_special_tokens=False,
    )
    expected_ids = native_ids + [tokenizer.eos_token_id]
    assert input_ids == expected_ids
    assert input_ids.count(tokenizer.eos_token_id) == 1
    assert input_ids[-1] == tokenizer.eos_token_id

    first_assistant_end = len(
        tokenizer.encode(
            _render_fake_glm_chat_template(messages[:2], add_generation_prompt=False),
            add_special_tokens=False,
        )
    )
    second_user_end = len(
        tokenizer.encode(
            _render_fake_glm_chat_template(messages[:3], add_generation_prompt=False),
            add_special_tokens=False,
        )
    )
    second_prompt_len = len(
        tokenizer.encode(
            _render_fake_glm_chat_template(messages[:3], add_generation_prompt=True),
            add_special_tokens=False,
        )
    )
    # Second user span (including the <|user|> that follows the first assistant) is ignored.
    assert labels[first_assistant_end:second_user_end] == [IGNORE_INDEX] * (second_user_end - first_assistant_end)
    # Final assistant content + eos are supervised; generation prefix is not.
    assert labels[second_user_end:second_prompt_len] == [IGNORE_INDEX] * (second_prompt_len - second_user_end)
    assert labels[second_prompt_len:] == expected_ids[second_prompt_len:]
    assert labels[-1] == tokenizer.eos_token_id
    one_id = tokenizer.encode("one", add_special_tokens=False)[0]
    two_id = tokenizer.encode("two", add_special_tokens=False)[0]
    assert one_id in labels
    assert two_id in labels


def test_glm5_next_rejects_pads_that_collide_with_unk():
    class _PadlessTokenizer(_Glm5NextSpecialTokenizer):
        unk_token_id = 7

        def convert_tokens_to_ids(self, token):
            return self.unk_token_id

    with pytest.raises(ValueError, match=r"requires the .*tokenizer tokens"):
        build_chat_template("glm5_next", _Glm5NextNativeProcessor(_PadlessTokenizer()))


def test_glm5_next_rejects_missing_media_marker():
    class _MissingBeginVideo(_Glm5NextSpecialTokenizer):
        def convert_tokens_to_ids(self, token):
            if token == "<|begin_of_video|>":
                return self.unk_token_id
            return super().convert_tokens_to_ids(token)

    with pytest.raises(ValueError, match=r"<\|begin_of_video\|>"):
        build_chat_template("glm5_next", _Glm5NextNativeProcessor(_MissingBeginVideo()))


@pytest.mark.parametrize("template_name", ["qwen2vl", "qwen3vl"])
def test_qwen_vl_accepts_a_tokenizer_that_only_knows_the_image_pad(template_name):
    # An image-only processor is a supported shape, and a tokenizer with no unk
    # id answers None for the video pad, which the remap compares against and
    # leaves alone. Rejecting it here would break a setup that trains today.
    class _ImageOnlyTokenizer(_VisionTokenizer):
        unk_token_id = None

        def convert_tokens_to_ids(self, token):
            return {"<|image_pad|>": 1, "<|vision_start|>": 3, "<|vision_end|>": 4}.get(token)

    template = build_chat_template(template_name, _Processor(_ImageOnlyTokenizer()))
    assert template.image_token_id == 1
    assert template.video_token_id is None


class _SpecialTokenTokenizer:
    """Emits one id per special token, so placeholders can be counted.

    ``_VisionTokenizer`` maps characters, which cannot represent ``<|video_pad|>``
    as a single id and so cannot express the placeholder-count contract.
    """

    pad_token_id = 0
    _SPECIALS = {
        "<|image_pad|>": 1,
        "<|video_pad|>": 2,
        "<|vision_start|>": 3,
        "<|vision_end|>": 4,
        "<|im_start|>": 5,
        "<|im_end|>": 6,
    }

    def convert_tokens_to_ids(self, token):
        return self._SPECIALS[token]

    def encode(self, text, add_special_tokens=False):
        ids, position = [], 0
        while position < len(text):
            for token, token_id in self._SPECIALS.items():
                if text.startswith(token, position):
                    ids.append(token_id)
                    position += len(token)
                    break
            else:
                # Offset well past the special ids and the TYPE2INDEX sentinels.
                ids.append(ord(text[position]) + 1000)
                position += 1
        return ids


class _Processor:
    """The minimum a multimodal template reads off a processor.

    Real processors carry the tokenizer and the video grid parameters together,
    which is why templates take one instead of a bare tokenizer.
    """

    def __init__(self, tokenizer, temporal_patch_size=2):
        self.tokenizer = tokenizer
        self.video_processor = SimpleNamespace(temporal_patch_size=temporal_patch_size)


def _video_metadata(total_num_frames, fps=2.0, frames_indices=None):
    from transformers.video_utils import VideoMetadata

    return VideoMetadata(
        total_num_frames=total_num_frames,
        fps=fps,
        frames_indices=list(range(total_num_frames)) if frames_indices is None else frames_indices,
    )


def test_qwen2vl_template_does_not_emit_mtp_labels():
    template = build_chat_template("qwen2vl", _Processor(_SpecialTokenTokenizer()))
    encoded = template.encode_messages([("user", ("text", "hi")), ("assistant", ("text", "ok"))], {})
    assert "mtp_labels" not in encoded


@pytest.mark.parametrize("sample_fps,max_frames", [(2.0, 4), (2.0, None), (1.0, None)])
def test_qwen_vl_transform_preserves_video_timestamps(sample_fps, max_frames):
    import re

    import torch
    from transformers import Qwen3VLVideoProcessor

    from veomni.data.data_transform import _process_sample_qwen_vl_base

    # Five seconds at 30 FPS. Each frame's pixels identify its source index.
    frames = torch.arange(150, dtype=torch.uint8)[:, None, None, None].expand(-1, 3, 32, 32).numpy()
    processor = SimpleNamespace(
        tokenizer=_SpecialTokenTokenizer(),
        video_processor=Qwen3VLVideoProcessor(size={"shortest_edge": 32 * 32, "longest_edge": 32 * 32}),
    )
    template = build_chat_template("qwen3vl", processor)
    sample = {
        "source": "LLaVA-Video-178K",
        "videos": [{"video": frames, "video_fps": 30.0}],
        "conversations": [{"from": "human", "value": "<image>\nDescribe the video."}],
    }

    def position_ids(**kwargs):
        return {"position_ids": torch.arange(kwargs["input_ids"].shape[-1]).view(1, 1, -1)}

    result = _process_sample_qwen_vl_base(
        sample, processor, template, position_ids, fps=sample_fps, max_frames=max_frames
    )[0]
    decoded = "".join(chr(i - 1000) for i in result["input_ids"].tolist() if i >= 1000)
    timestamps = re.findall(r"<([\d.]+) seconds>", decoded)
    # Recover the selected frames independently from processor pixel output.
    # Constant-color patches preserve their source frame value through normalization.
    pixels = result["pixel_values_videos"]
    patch_size = processor.video_processor.patch_size
    temporal = processor.video_processor.temporal_patch_size
    selected = (pixels.reshape(-1, 3, temporal, patch_size, patch_size)[:, 0, :, 0, 0] * 0.5 + 0.5) * 255
    selected = selected.round().reshape(-1).tolist()
    # At 32x32 there are four spatial patches per time block; take one copy.
    spatial_patches = int(result["video_grid_thw"][0, 1:].prod())
    source_pairs = [selected[i : i + temporal] for i in range(0, len(selected), spatial_patches * temporal)]
    expected = [f"{(pair[0] + pair[-1]) / (2 * 30):.1f}" for pair in source_pairs]
    assert timestamps == expected
    assert float(timestamps[-1]) > 4.0


# Frame/token pairs read off the real Qwen3VLVideoProcessor (temporal_patch_size=2,
# merge_size=2) at 128x128: the processor pads an odd frame count up, so 15 and 16
# frames both yield grid_t=8 and 128 tokens.
@pytest.mark.parametrize("num_frames, num_video_tokens", [(4, 72), (8, 64), (15, 128), (16, 128), (17, 144)])
def test_qwen3vl_emits_one_video_placeholder_per_processor_token(num_frames, num_video_tokens):
    # The vision tower produces exactly num_video_tokens embeddings, and
    # process_sample_qwen_vl builds video_mask from these placeholder positions.
    # Any shortfall silently misaligns visual features against text positions.
    template = build_chat_template("qwen3vl", _Processor(_SpecialTokenTokenizer()))

    encoded = template.encode_messages(
        [("user", ("video", None))],
        {"video": [num_video_tokens]},
        video_metadata=[_video_metadata(num_frames)],
    )

    emitted = int((encoded["input_ids"] == TYPE2INDEX["input"]["video"]).sum())
    assert emitted == num_video_tokens


@pytest.mark.parametrize("num_frames, num_video_tokens", [(8, 65), (17, 100), (16, 1)])
def test_qwen3vl_rejects_a_video_token_count_it_cannot_lay_out_evenly(num_frames, num_video_tokens):
    # The chunk count is re-derived from frames_indices instead of being taken
    # from video_grid_thw, so it only matches the processor while the two agree.
    # Flooring the split would emit fewer placeholders than there are embeddings
    # and misalign every visual feature after the shortfall, silently.
    template = build_chat_template("qwen3vl", _Processor(_SpecialTokenTokenizer()))

    with pytest.raises(ValueError, match="divide evenly"):
        template.encode_messages(
            [("user", ("video", None))],
            {"video": [num_video_tokens]},
            video_metadata=[_video_metadata(num_frames)],
        )


@pytest.mark.parametrize("template_name", ["qwen2vl", "qwen3vl"])
@pytest.mark.parametrize("modality", ["image", "video"])
def test_encode_messages_names_the_modality_whose_counts_ran_out(template_name, modality):
    # Bare StopIteration from inside a dataloader worker gives no clue which
    # modality was short.
    template = build_chat_template(template_name, _Processor(_SpecialTokenTokenizer()))

    with pytest.raises(ValueError, match=f"{modality.capitalize()} token number is missing"):
        template.encode_messages(
            [("user", (modality, None))],
            {},
            video_metadata=[_video_metadata(16)],
        )


def test_qwen3vl_does_not_pad_the_caller_video_metadata():
    # VideoMetadata.frames_indices is declared list[int]. The odd frame count
    # forces the merge-size padding, which must not land on the caller's list.
    metadata = _video_metadata(15)
    frames_indices_before = list(metadata.frames_indices)

    template = build_chat_template("qwen3vl", _Processor(_SpecialTokenTokenizer()))
    template.encode_messages([("user", ("video", None))], {"video": [128]}, video_metadata=[metadata])

    assert list(metadata.frames_indices) == frames_indices_before


@pytest.mark.parametrize("num_image_tokens", [1, 7, 64])
def test_qwen2vl_emits_one_image_placeholder_per_processor_token(num_image_tokens):
    template = build_chat_template("qwen2vl", _Processor(_SpecialTokenTokenizer()))

    encoded = template.encode_messages([("user", ("image", None))], {"image": [num_image_tokens]})

    emitted = int((encoded["input_ids"] == TYPE2INDEX["input"]["image"]).sum())
    assert emitted == num_image_tokens


@pytest.mark.parametrize("template_name", ["qwen2vl", "qwen3vl"])
def test_input_ids_carry_no_negative_id_other_than_the_input_sentinels(template_name):
    # process_sample_qwen_vl only zeroes the input sentinels, so any other
    # negative id survives into the embedding lookup. An image in an assistant
    # turn used to produce one.
    template = build_chat_template(template_name, _Processor(_SpecialTokenTokenizer()))

    encoded = template.encode_messages(
        [("user", ("text", "draw a cat")), ("assistant", ("image", None))],
        {"image": [4]},
    )

    negatives = {int(i) for i in encoded["input_ids"] if i < 0}
    assert negatives <= {TYPE2INDEX["input"]["image"], TYPE2INDEX["input"]["video"]}


def test_qwen3vl_leaves_the_video_processor_alone_without_video():
    # The grid parameter is only meaningful for video, and a processor built for
    # an image-only model has no video side to read it from.
    class _ImageOnlyProcessor:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

    template = build_chat_template("qwen3vl", _ImageOnlyProcessor(_SpecialTokenTokenizer()))

    encoded = template.encode_messages(
        [("user", ("image", None), ("text", "what is this"))],
        {"image": [4]},
    )

    assert int((encoded["input_ids"] == TYPE2INDEX["input"]["image"]).sum()) == 4


@pytest.mark.parametrize("temporal_patch_size, num_chunks", [(2, 4), (4, 2)])
def test_qwen3vl_chunks_time_the_way_its_processor_patched_it(temporal_patch_size, num_chunks):
    # 8 frames give 4 chunks at 2 and 2 chunks at 4. The template reads this off
    # its own processor so the layout cannot drift from the grid that processor
    # derived; models reusing this template need not all patch time by 2.
    template = build_chat_template(
        "qwen3vl", _Processor(_SpecialTokenTokenizer(), temporal_patch_size=temporal_patch_size)
    )

    encoded = template.encode_messages(
        [("user", ("video", None))],
        {"video": [64]},
        video_metadata=[_video_metadata(8)],
    )

    # One vision_start per time chunk.
    assert int((encoded["input_ids"] == 3).sum()) == num_chunks
    assert int((encoded["input_ids"] == TYPE2INDEX["input"]["video"]).sum()) == 64


def test_qwen2vl_tolerates_the_video_metadata_qwen3vl_needs():
    # One call site feeds every multimodal template, and configs/multimodal/qwen2_vl
    # ships this combination.
    template = build_chat_template("qwen2vl", _Processor(_SpecialTokenTokenizer()))

    encoded = template.encode_messages(
        [("user", ("text", "hello")), ("assistant", ("text", "hi"))],
        {},
        video_metadata=[],
    )

    assert len(encoded["input_ids"]) > 0


def test_qwen_vl_variants_share_one_tokenize_and_remap():
    # The variants differ only in how they render messages. If a subclass grows
    # its own copy of the tail, a change to the modality contract can land in one
    # and miss the other.
    assert Qwen3VLChatTemplate._tokenize_and_remap is Qwen2VLChatTemplate._tokenize_and_remap


def test_qwen_vl_variants_render_the_same_ids_for_a_text_only_turn():
    # Same input, same tail: the only intended difference is Qwen2-VL's system
    # prompt, so dropping it must make the two outputs identical.
    class NoSystemPrompt(Qwen2VLChatTemplate):
        def _get_system_message(self):
            return None

    messages = [("user", ("text", "hi")), ("assistant", ("text", "hello"))]
    qwen2 = NoSystemPrompt(_Processor(_SpecialTokenTokenizer())).encode_messages(messages, {})
    qwen3 = Qwen3VLChatTemplate(_Processor(_SpecialTokenTokenizer())).encode_messages(messages, {})

    for key in ("input_ids", "attention_mask", "labels"):
        assert qwen2[key].tolist() == qwen3[key].tolist(), key


@pytest.mark.parametrize("template_name", ["qwen2vl", "qwen3vl"])
def test_encode_messages_does_not_consume_the_caller_token_counts(template_name):
    # The caller derives these counts from grid_thw and owns the dict; a template
    # must read them, not consume them.
    num_tokens = {"image": [4]}
    template = build_chat_template(template_name, _Processor(_SpecialTokenTokenizer()))

    template.encode_messages([("user", ("image", None))], num_tokens)

    assert num_tokens == {"image": [4]}


def test_qwen_omni_transform_treats_null_conversations_as_absent(monkeypatch):
    from veomni.data import multimodal
    from veomni.data.data_transform import process_sample_qwen_omni

    seen = {}

    def fake_conv_preprocess(source, conversations, **kwargs):
        seen["source"] = source
        seen["conversations"] = conversations
        return []

    class _Tokenizer:
        unk_token_id = -1

        def convert_tokens_to_ids(self, token):
            return {
                "<|image_pad|>": 10,
                "<|video_pad|>": 11,
                "<|audio_pad|>": 12,
                "user": 13,
                "assistant": 14,
            }[token]

    class _Processor:
        tokenizer = _Tokenizer()

        def apply_chat_template(self, conversations, tokenize=False):
            return "prompt"

        def __call__(self, **_kwargs):
            return SimpleNamespace(
                data={
                    "input_ids": torch.tensor([[13, 3, 14, 4]], dtype=torch.long),
                    "attention_mask": torch.ones(1, 4, dtype=torch.long),
                }
            )

    def position_id_func(**_kwargs):
        return {"position_ids": torch.zeros(1, 4, dtype=torch.long)}

    monkeypatch.setattr(multimodal, "conv_preprocess", fake_conv_preprocess)
    sample = {"source_name": "tulu-3-sft-mixture", "conversations": None, "messages": []}

    result = process_sample_qwen_omni(sample, processor=_Processor(), position_id_func=position_id_func)[0]

    assert seen["source"] == "tulu-3-sft-mixture"
    assert seen["conversations"] is sample
    assert result["input_ids"].tolist() == [13, 3, 14, 4]
