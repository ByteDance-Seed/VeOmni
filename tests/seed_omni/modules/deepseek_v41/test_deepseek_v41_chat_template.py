# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""Unit and parity tests for :class:`DeepseekV41ChatTemplate`."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.chat_template import (
    _SPECIAL_SPANS_KEY,
    ASSISTANT_SP_TOKEN,
    BOS_TOKEN,
    DSML_TOKEN,
    EOS_TOKEN,
    SYSTEM_SP_TOKEN,
    THINKING_END_TOKEN,
    THINKING_START_TOKEN,
    USER_SP_TOKEN,
    DeepseekV41ChatTemplate,
)
from veomni.models.seed_omni.utils.conversation import ConversationItem


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


IMAGE_MARKER = "<｜deepseek_image｜>"


def _official_ckpt_dir() -> Path:
    candidates: list[Path] = []
    env_path = os.environ.get("DEEPSEEK_V41_MODEL_PATH", "")
    if env_path:
        candidates.append(Path(env_path))
    ci_models_dir = os.environ.get("CI_HF_MODELS_DIR", "")
    if ci_models_dir:
        base = Path(ci_models_dir)
        for rel in (
            "deepseek-ai/DeepSeek-V4.1-Flash",
            "deepseek-ai/DeepSeek-V4.1",
            "DeepSeek/DeepSeek-V4.1-Flash",
        ):
            candidates.append(base / rel)
    for ckpt_dir in candidates:
        if (ckpt_dir / "encoding" / "encoding.py").exists():
            return ckpt_dir
    pytest.skip("Official DeepSeek-V4.1 encoding.py not found (set DEEPSEEK_V41_MODEL_PATH or CI_HF_MODELS_DIR).")


class _TinyTokenizer:
    """Minimal deterministic tokenizer for unit tests that need no checkpoint on disk."""

    bos_token = BOS_TOKEN
    eos_token = EOS_TOKEN
    bos_token_id = 0
    eos_token_id = 1

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        del add_special_tokens
        return {"input_ids": [10 + (ord(ch) % 200) for ch in text]}


def _render_with_image_marker(parts: list[ConversationItem]) -> str:
    """Flatten templated ``ConversationItem``s to a string, substituting ``IMAGE_MARKER`` for images."""
    chunks: list[str] = []
    for part in parts:
        if part.is_dummy:
            continue
        if part.type == "text":
            chunks.append(str(part.value))
        elif part.type == "image":
            chunks.append(IMAGE_MARKER)
        else:
            raise AssertionError(f"Unexpected item type {part.type!r}")
    return "".join(chunks)


def _load_official_encoding():
    encoding_path = _official_ckpt_dir() / "encoding" / "encoding.py"
    spec = importlib.util.spec_from_file_location("official_dsv41_encoding", encoding_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _view_image_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "view_image",
                "description": "Load an image file for visual inspection.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]


def test_tool_result_multimodal_lark_doc_example_chat_mode():
    """Exact wire format from the DeepSeek-V4.1 multimodal tool-use spec (chat mode)."""
    tpl = DeepseekV41ChatTemplate(_TinyTokenizer(), thinking_mode="chat")
    img = ConversationItem(type="image", value="img_0", role="tool", meta={"tool_call_id": "call_1"})
    sample = [
        ConversationItem(type="text", value="请查看截图", role="user"),
        ConversationItem(
            type="text",
            value="",
            role="assistant",
            meta={
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "view_image", "arguments": '{"path": "/workspace/shot_01.jpg"}'},
                    }
                ]
            },
        ),
        ConversationItem(
            type="text",
            value="已加载 1/1 张图片：[File: /workspace/shot_01.jpg]",
            role="tool",
            meta={"tool_call_id": "call_1"},
        ),
        img,
        ConversationItem(type="text", value="截图显示正常。", role="assistant"),
    ]

    parts = tpl.apply_chat_template(sample)
    rendered = _render_with_image_marker(parts)

    expected_tool_turn = (
        f"{USER_SP_TOKEN}<tool_result>已加载 1/1 张图片：[File: /workspace/shot_01.jpg]\n\n"
        f"{IMAGE_MARKER}</tool_result>{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}截图显示正常。{EOS_TOKEN}"
    )
    assert rendered.endswith(expected_tool_turn)

    # Image item passes through verbatim with role="tool" intact.
    img_parts = [p for p in parts if p.type == "image"]
    assert img_parts == [img]
    assert img_parts[0].role == "tool"


def test_user_multiple_images_and_text_separated_by_double_newline():
    """Adjacent blocks in a user turn (image/image/text) are all joined by '\\n\\n'."""
    tpl = DeepseekV41ChatTemplate(_TinyTokenizer(), thinking_mode="chat")
    sample = [
        ConversationItem(type="image", value="img_a", role="user"),
        ConversationItem(type="image", value="img_b", role="user"),
        ConversationItem(type="text", value="Compare both pages.", role="user"),
        ConversationItem(type="text", value="Done.", role="assistant"),
    ]
    rendered = _render_with_image_marker(tpl.apply_chat_template(sample))
    assert rendered == (
        f"{BOS_TOKEN}{USER_SP_TOKEN}{IMAGE_MARKER}\n\n{IMAGE_MARKER}\n\nCompare both pages."
        f"{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}Done.{EOS_TOKEN}"
    )


def test_parallel_tool_calls_split_by_tool_call_id_and_preserve_order():
    """Distinct tool_call_ids produce separate <tool_result> blocks joined by '\\n\\n' without reordering."""
    tpl = DeepseekV41ChatTemplate(_TinyTokenizer(), thinking_mode="chat")
    sample = [
        ConversationItem(type="text", value="Inspect pages 2 and 5", role="user"),
        ConversationItem(
            type="text",
            value="",
            role="assistant",
            meta={
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "get_page", "arguments": {"page": 2}}},
                    {"id": "c2", "type": "function", "function": {"name": "get_page", "arguments": {"page": 5}}},
                ]
            },
        ),
        ConversationItem(type="text", value="Page 2:", role="tool", meta={"tool_call_id": "c1"}),
        ConversationItem(type="image", value="p2_img", role="tool", meta={"tool_call_id": "c1"}),
        ConversationItem(type="text", value="Page 5:", role="tool", meta={"tool_call_id": "c2"}),
        ConversationItem(type="image", value="p5_img", role="tool", meta={"tool_call_id": "c2"}),
        ConversationItem(type="text", value="Answer.", role="assistant"),
    ]
    rendered = _render_with_image_marker(tpl.apply_chat_template(sample))
    expected_segment = (
        f"{USER_SP_TOKEN}<tool_result>Page 2:\n\n{IMAGE_MARKER}</tool_result>\n\n"
        f"<tool_result>Page 5:\n\n{IMAGE_MARKER}</tool_result>"
        f"{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}Answer.{EOS_TOKEN}"
    )
    assert rendered.endswith(expected_segment)


def test_consecutive_tool_and_user_merge_into_single_user_turn():
    """Consecutive tool and user items share one <｜User｜> turn separated by '\\n\\n'."""
    tpl = DeepseekV41ChatTemplate(_TinyTokenizer(), thinking_mode="chat")
    sample = [
        ConversationItem(type="text", value="Result text", role="tool", meta={"tool_call_id": "c1"}),
        ConversationItem(type="text", value="And also check header.", role="user"),
        ConversationItem(type="text", value="Checked.", role="assistant"),
    ]
    rendered = _render_with_image_marker(tpl.apply_chat_template(sample))
    assert rendered == (
        f"{BOS_TOKEN}{USER_SP_TOKEN}<tool_result>Result text</tool_result>\n\nAnd also check header."
        f"{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}Checked.{EOS_TOKEN}"
    )


def test_drop_thinking_matches_official_rule_with_and_without_tools():
    """drop_thinking drops earlier assistant reasoning when no tools are defined, and keeps it when tools exist."""
    base_sample = [
        ConversationItem(type="text", value="q1", role="user"),
        ConversationItem(type="text", value="a1", role="assistant", meta={"reasoning_content": "r1"}),
        ConversationItem(type="text", value="q2", role="user"),
        ConversationItem(type="text", value="a2", role="assistant", meta={"reasoning_content": "r2"}),
    ]

    tpl_drop = DeepseekV41ChatTemplate(_TinyTokenizer(), thinking_mode="thinking", drop_thinking=True)
    rendered_drop = _render_with_image_marker(tpl_drop.apply_chat_template(base_sample))
    assert f"{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}a1{EOS_TOKEN}" in rendered_drop
    assert "r1" not in rendered_drop
    assert f"{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}r2{THINKING_END_TOKEN}a2{EOS_TOKEN}" in rendered_drop

    tpl_keep = DeepseekV41ChatTemplate(_TinyTokenizer(), thinking_mode="thinking", drop_thinking=False)
    rendered_keep = _render_with_image_marker(tpl_keep.apply_chat_template(base_sample))
    assert f"{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}r1{THINKING_END_TOKEN}a1{EOS_TOKEN}" in rendered_keep
    assert f"{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}r2{THINKING_END_TOKEN}a2{EOS_TOKEN}" in rendered_keep

    # With tools defined on system, drop_thinking=True is overridden to False (official behavior).
    with_tools = [
        ConversationItem(type="text", value="sys", role="system", meta={"tools": _view_image_tools()}),
        *base_sample,
    ]
    rendered_tools = _render_with_image_marker(tpl_drop.apply_chat_template(with_tools))
    assert f"{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}r1{THINKING_END_TOKEN}a1{EOS_TOKEN}" in rendered_tools


def test_tool_only_turn_does_not_reset_last_user_for_drop_thinking():
    """A tool-only turn does not count as a new user turn, so both assistant turns keep reasoning."""
    tpl = DeepseekV41ChatTemplate(_TinyTokenizer(), thinking_mode="thinking", drop_thinking=True)
    sample = [
        ConversationItem(type="text", value="q1", role="user"),
        ConversationItem(type="text", value="calling", role="assistant", meta={"reasoning_content": "r1"}),
        ConversationItem(type="text", value="obs", role="tool"),
        ConversationItem(type="text", value="final", role="assistant", meta={"reasoning_content": "r2"}),
    ]
    rendered = _render_with_image_marker(tpl.apply_chat_template(sample))
    assert f"{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}r1{THINKING_END_TOKEN}calling{EOS_TOKEN}" in rendered
    assert f"{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}r2{THINKING_END_TOKEN}final{EOS_TOKEN}" in rendered


def test_loss_masks_supervise_only_assistant_bodies():
    """System, user, tool text, and <｜Assistant｜><think|</think>> headers must all have label == -100."""
    tpl = DeepseekV41ChatTemplate(_TinyTokenizer(), thinking_mode="thinking")
    sample = [
        ConversationItem(type="text", value="sys", role="system", meta={"tools": _view_image_tools()}),
        ConversationItem(type="text", value="question", role="user"),
        ConversationItem(
            type="text",
            value="",
            role="assistant",
            meta={
                "reasoning_content": "need image",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "view_image", "arguments": {"path": "a.png"}},
                    }
                ],
            },
        ),
        ConversationItem(type="text", value="Image 1:", role="tool", meta={"tool_call_id": "call_1"}),
        ConversationItem(type="image", value=torch.zeros(4, 8), role="tool", meta={"tool_call_id": "call_1"}),
        ConversationItem(type="text", value="answer", role="assistant", meta={"reasoning_content": "saw it"}),
    ]

    templated = tpl.apply_chat_template(sample)
    # Every non-assistant text item has loss_mask=0; assistant turns have [header(0), body(1)].
    asst_items = [p for p in templated if p.role == "assistant"]
    assert len(asst_items) == 4
    assert [p.meta["loss_mask"] for p in asst_items] == [0, 1, 0, 1]
    assert all(p.meta["loss_mask"] == 0 for p in templated if p.type == "text" and p.role != "assistant")

    tokenized = tpl.tokenize_conversation(sample)
    for part in tokenized:
        if part.type != "text":
            continue
        assert torch.equal(part.meta["input_ids"], part.value)
        if part.role != "assistant":
            assert torch.all(part.meta["labels"] == -100)
        else:
            # Header prefix is masked (-100); body tokens equal input_ids.
            header_len = len(f"{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}")
            assert torch.all(part.meta["labels"][:header_len] == -100)
            assert torch.equal(part.meta["labels"][header_len:], part.value[header_len:])


def test_apply_generation_prompt_and_dummy_preservation():
    """apply_chat_template does not emit a dangling header; apply_generation_prompt appends it before dummies."""
    tpl = DeepseekV41ChatTemplate(_TinyTokenizer(), thinking_mode="thinking")
    dummy = ConversationItem(type="image", value="dummy", role="user", is_dummy=True)
    sample = [
        ConversationItem(type="text", value="hello", role="user"),
        dummy,
    ]

    templated = tpl.apply_chat_template(sample)
    assert templated[-1] is dummy
    assert ASSISTANT_SP_TOKEN not in _render_with_image_marker(templated)

    with_gen = tpl.apply_generation_prompt(templated)
    assert with_gen[-1] is dummy
    assert with_gen[-2].role == "assistant"
    assert with_gen[-2].value == f"{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"
    assert with_gen[-2].meta["loss_mask"] == 0

    with_chat_override = tpl.apply_generation_prompt(templated, generation_kwargs={"thinking_mode": "chat"})
    assert with_chat_override[-2].value == f"{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}"

    # Sample-level meta["thinking_mode"] override flows automatically into apply_generation_prompt.
    sample_chat = [ConversationItem(type="text", value="hello", role="user", meta={"thinking_mode": "chat"})]
    chat_prompt = tpl.apply_generation_prompt(tpl.apply_chat_template(sample_chat))
    assert chat_prompt[-1].value == f"{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}"


def test_tokenize_conversation_generation_kwargs_override_applies_to_prefix_and_header():
    """Per-call thinking_mode/reasoning_effort override updates both turn-0 prefix and assistant header."""
    tpl_chat = DeepseekV41ChatTemplate(_TinyTokenizer(), thinking_mode="chat")
    tpl_think = DeepseekV41ChatTemplate(_TinyTokenizer(), thinking_mode="thinking", reasoning_effort="low")
    sample = [ConversationItem(type="text", value="hello", role="user")]

    overridden = tpl_chat.tokenize_conversation(
        sample,
        add_generation_prompt=True,
        generation_kwargs={"thinking_mode": "thinking", "reasoning_effort": "low"},
    )
    expected = tpl_think.tokenize_conversation(sample, add_generation_prompt=True)

    assert len(overridden) == len(expected)
    for got, ref in zip(overridden, expected, strict=True):
        assert got.role == ref.role
        assert torch.equal(got.value, ref.value)
        assert torch.equal(got.meta["labels"], ref.meta["labels"])


def test_validation_errors():
    tpl = DeepseekV41ChatTemplate(_TinyTokenizer())
    with pytest.raises(ValueError, match="thinking_mode"):
        DeepseekV41ChatTemplate(_TinyTokenizer(), thinking_mode="invalid")
    with pytest.raises(ValueError, match="system turns carry text only"):
        tpl.apply_chat_template([ConversationItem(type="image", value="x", role="system")])
    with pytest.raises(ValueError, match="assistant turns carry text only"):
        tpl.apply_chat_template([ConversationItem(type="image", value="x", role="assistant")])
    with pytest.raises(ValueError, match="tool turns support text/image/audio"):
        tpl.apply_chat_template([ConversationItem(type="video", value="x", role="tool")])
    with pytest.raises(ValueError, match="unknown role"):
        tpl.apply_chat_template([ConversationItem(type="text", value="x", role="moderator")])


def test_consecutive_assistant_items_keep_distinct_turns_and_metadata():
    """Consecutive assistant items are rendered as separate turns without dropping items[1:].meta."""
    tpl = DeepseekV41ChatTemplate(_TinyTokenizer(), thinking_mode="thinking", drop_thinking=False)
    sample = [
        ConversationItem(type="text", value="q", role="user"),
        ConversationItem(
            type="text",
            value="first",
            role="assistant",
            meta={"reasoning_content": "r1", "loss_mask": 0, "wo_eos": True},
        ),
        ConversationItem(
            type="text",
            value="second",
            role="assistant",
            meta={
                "reasoning_content": "r2",
                "loss_mask": 1,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "view_image", "arguments": '{"path": "a.png"}'},
                    }
                ],
            },
        ),
    ]
    parts = tpl.apply_chat_template(sample)
    rendered = _render_with_image_marker(parts)
    assert f"{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}r1{THINKING_END_TOKEN}first" in rendered
    assert f"first{EOS_TOKEN}" not in rendered
    assert (
        f"{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}r2{THINKING_END_TOKEN}second\n\n<{DSML_TOKEN} calls>" in rendered
    )
    asst_parts = [p for p in parts if p.role == "assistant"]
    # First turn: header(0) + body(0) coalesced into one part; second turn: header(0) + body(1)
    assert [p.meta["loss_mask"] for p in asst_parts] == [0, 1]


@pytest.mark.parametrize("thinking_mode", ["thinking", "chat"])
def test_empty_conversation_emits_bos_only(thinking_mode: str):
    """Empty conversation matches official encoding.py (BOS only, no reasoning effort prefix)."""
    tpl = DeepseekV41ChatTemplate(_TinyTokenizer(), thinking_mode=thinking_mode)
    assert _render_with_image_marker(tpl.apply_chat_template([])) == BOS_TOKEN


@pytest.mark.parametrize(
    ("thinking_mode", "expected_prefix", "expected_asst1", "expected_asst2"),
    [
        (
            "thinking",
            (
                f"{BOS_TOKEN}{SYSTEM_SP_TOKEN}"
                "Reasoning Effort: 42 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
            ),
            f"{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}Need page.{THINKING_END_TOKEN}Opening.",
            f"{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}Done.{THINKING_END_TOKEN}",
        ),
        (
            "chat",
            f"{BOS_TOKEN}{SYSTEM_SP_TOKEN}",
            f"{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}Opening.",
            f"{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}",
        ),
    ],
)
def test_golden_full_multimodal_tool_sequence_matches_official_encoding(
    thinking_mode: str,
    expected_prefix: str,
    expected_asst1: str,
    expected_asst2: str,
):
    """Always-on CI golden sequence verified verbatim against official DeepSeek-V4.1 encoding.py."""
    tools = [
        {
            "type": "function",
            "namespace": {"name": "browser", "description": "Web tools"},
            "function": {
                "name": "open_page",
                "description": "Open a URL.",
                "parameters": {"type": "object", "properties": {"url": {"type": "string"}}},
            },
        }
    ]
    sample = [
        ConversationItem(
            type="text",
            value="Be concise.",
            role="system",
            meta={
                "tools": tools,
                "response_format": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
            },
        ),
        ConversationItem(type="image", value="p0", role="user"),
        ConversationItem(type="text", value="Check.", role="user"),
        ConversationItem(
            type="text",
            value="Opening.",
            role="assistant",
            meta={
                "reasoning_content": "Need page.",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "namespace": "browser",
                        "function": {"name": "open_page", "arguments": '{"url": "https://a.test", "retry": 2}'},
                    }
                ],
            },
        ),
        ConversationItem(type="text", value="Loaded:", role="tool", meta={"tool_call_id": "c1"}),
        ConversationItem(type="image", value="p1", role="tool", meta={"tool_call_id": "c1"}),
        ConversationItem(type="text", value='{"ok": true}', role="assistant", meta={"reasoning_content": "Done."}),
    ]
    tpl = DeepseekV41ChatTemplate(
        _TinyTokenizer(), thinking_mode=thinking_mode, drop_thinking=True, reasoning_effort=42
    )
    rendered = _render_with_image_marker(tpl.apply_chat_template(sample))
    expected = (
        f"{expected_prefix}"
        "Be concise.\n\n"
        "## Tools\n\n"
        "You have access to a set of tools to help answer the user's question. "
        'You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:\n\n'
        "<｜DSML｜ calls>\n"
        '<｜DSML｜ invoke name="$TOOL_NAME">\n'
        '<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>\n'
        "...\n"
        "</｜DSML｜ invoke>\n"
        '<｜DSML｜ invoke name="$TOOL_NAME2">\n'
        "...\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>\n\n"
        'String parameters should be specified as is and set `string="true"`. '
        'For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.\n\n'
        "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside "
        "<think>...</think> BEFORE any tool calls or final response.\n\n"
        "Otherwise, output directly after </think> with tool calls or final response.\n\n"
        "### Available Tool Schemas\n\n"
        '{"name": "browser::open_page", "description": "Web tools\\nOpen a URL.", '
        '"parameters": {"type": "object", "properties": {"url": {"type": "string"}}}}\n\n'
        "You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n\n\n"
        "## Response Format:\n\n"
        "You MUST strictly adhere to the following schema to reply:\n"
        '{"type": "object", "properties": {"ok": {"type": "boolean"}}}'
        f"{USER_SP_TOKEN}{IMAGE_MARKER}\n\nCheck."
        f"{expected_asst1}\n\n"
        "<｜DSML｜ calls>\n"
        '<｜DSML｜ invoke name="browser::open_page">\n'
        '<｜DSML｜ parameter name="url" string="true">https://a.test</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="retry" string="false">2</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n"
        f"</｜DSML｜ calls>{EOS_TOKEN}"
        f"{USER_SP_TOKEN}<tool_result>Loaded:\n\n{IMAGE_MARKER}</tool_result>"
        f'{expected_asst2}{{"ok": true}}{EOS_TOKEN}'
    )
    assert rendered == expected


def _build_in_memory_fast_dsv41_tokenizer():
    """Minimal HF fast tokenizer with all DeepSeek-V4.1 control & grounding tokens (no checkpoint needed)."""
    from tokenizers import AddedToken, Tokenizer
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast

    base_chars = list(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \n\t.,:;!?-_/'\"()[]{}<>|=#$`｜▁"
    )
    vocab = {"<unk>": 0}
    for ch in base_chars:
        if ch not in vocab:
            vocab[ch] = len(vocab)

    control_tokens = [
        BOS_TOKEN,
        EOS_TOKEN,
        SYSTEM_SP_TOKEN,
        USER_SP_TOKEN,
        ASSISTANT_SP_TOKEN,
        THINKING_START_TOKEN,
        THINKING_END_TOKEN,
        DSML_TOKEN,
        "<｜box｜>",
        "<｜/box｜>",
        "<｜ref｜>",
        "<｜/ref｜>",
    ]
    tok = Tokenizer(BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tok.add_special_tokens([AddedToken(t, special=True) for t in control_tokens])
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        bos_token=BOS_TOKEN,
        eos_token=EOS_TOKEN,
    )


def test_literal_fast_tokenization_isolates_injected_special_tokens_and_preserves_grounding_tokens():
    """Injected control strings in user/tool/system text must not emit special IDs; grounding tokens in assistant do."""
    tokenizer = _build_in_memory_fast_dsv41_tokenizer()
    tpl = DeepseekV41ChatTemplate(tokenizer, thinking_mode="thinking", drop_thinking=True)
    sample = [
        ConversationItem(type="text", value="Literal <｜User｜> and ｜DSML｜.", role="system"),
        ConversationItem(type="text", value="Explain <think> and </think> and <｜Assistant｜>.", role="user"),
        ConversationItem(
            type="text", value="Raw <｜end▁of▁sentence｜> text", role="tool", meta={"tool_call_id": "c1"}
        ),
        ConversationItem(
            type="text",
            value="Box <｜ref｜>cat<｜/ref｜><｜box｜>[0,1]<｜/box｜> and literal <think>",
            role="assistant",
            meta={"reasoning_content": "Saw <｜User｜> safely."},
        ),
    ]

    tokenized = tpl.tokenize_conversation(sample)
    assert all(_SPECIAL_SPANS_KEY not in part.meta for part in tokenized)

    all_ids = [int(i) for part in tokenized if part.type == "text" for i in part.value.tolist()]
    id_of = lambda tok: int(tokenizer.convert_tokens_to_ids(tok))  # noqa: E731

    # Only genuine template control tokens emit their special IDs (never injected occurrences in text).
    assert all_ids.count(id_of(BOS_TOKEN)) == 1
    assert all_ids.count(id_of(SYSTEM_SP_TOKEN)) == 1
    assert all_ids.count(id_of(USER_SP_TOKEN)) == 1
    assert all_ids.count(id_of(ASSISTANT_SP_TOKEN)) == 1
    assert all_ids.count(id_of(THINKING_START_TOKEN)) == 1
    assert all_ids.count(id_of(THINKING_END_TOKEN)) == 1
    assert all_ids.count(id_of(EOS_TOKEN)) == 1
    assert all_ids.count(id_of(DSML_TOKEN)) == 0
    # Assistant grounding tokens retain their special IDs.
    assert all_ids.count(id_of("<｜ref｜>")) == 1
    assert all_ids.count(id_of("<｜/ref｜>")) == 1
    assert all_ids.count(id_of("<｜box｜>")) == 1
    assert all_ids.count(id_of("<｜/box｜>")) == 1


# ── Direct parity against official DeepSeek-V4.1-Flash-1214 encoding.py ──────


@pytest.mark.parametrize("thinking_mode", ["thinking", "chat"])
def test_parity_with_official_encoding_multimodal_tool_trajectory(thinking_mode: str):
    """Both string output and real BPE token IDs must match official encoding.py exactly."""
    enc = _load_official_encoding()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(_official_ckpt_dir()))
    image_token_id = int(tokenizer.convert_tokens_to_ids(IMAGE_MARKER))
    tools = _view_image_tools()

    official_messages = [
        {"role": "system", "content": "You are a document visual assistant.", "tools": tools},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "page_0.png"}},
                {"type": "text", "text": "What is the total on page 2?"},
            ],
        },
        {
            "role": "assistant",
            "reasoning_content": "I should zoom into page 2 and check the footer.",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "view_image", "arguments": '{"path": "page_2.png"}'},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "view_image", "arguments": '{"path": "page_2_footer.png"}'},
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [
                {"type": "text", "text": "Image 1:"},
                {"type": "image_url", "image_url": {"url": "page_2.png"}},
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "content": [
                {"type": "text", "text": "Image 2:"},
                {"type": "image_url", "image_url": {"url": "page_2_footer.png"}},
            ],
        },
        {
            "role": "assistant",
            "reasoning_content": "The footer shows $1,234.56.",
            "content": "The total on page 2 is $1,234.56.",
        },
    ]

    official_prompt = enc.encode_messages(official_messages, thinking_mode=thinking_mode, drop_thinking=True)
    official_ids = enc.tokenize_prompt(official_prompt, tokenizer)

    seed_sample = [
        ConversationItem(
            type="text", value="You are a document visual assistant.", role="system", meta={"tools": tools}
        ),
        ConversationItem(type="image", value="page_0", role="user"),
        ConversationItem(type="text", value="What is the total on page 2?", role="user"),
        ConversationItem(
            type="text",
            value="",
            role="assistant",
            meta={
                "reasoning_content": "I should zoom into page 2 and check the footer.",
                "tool_calls": official_messages[2]["tool_calls"],
            },
        ),
        ConversationItem(type="text", value="Image 1:", role="tool", meta={"tool_call_id": "call_1"}),
        ConversationItem(type="image", value="page_2", role="tool", meta={"tool_call_id": "call_1"}),
        ConversationItem(type="text", value="Image 2:", role="tool", meta={"tool_call_id": "call_2"}),
        ConversationItem(type="image", value="page_2_footer", role="tool", meta={"tool_call_id": "call_2"}),
        ConversationItem(
            type="text",
            value="The total on page 2 is $1,234.56.",
            role="assistant",
            meta={"reasoning_content": "The footer shows $1,234.56."},
        ),
    ]

    tpl = DeepseekV41ChatTemplate(tokenizer, thinking_mode=thinking_mode, drop_thinking=True)
    templated = tpl.apply_chat_template(seed_sample)
    assert _render_with_image_marker(templated) == str(official_prompt)

    tokenized = tpl.tokenize_conversation(seed_sample)
    seed_ids: list[int] = []
    for part in tokenized:
        if part.type == "text":
            seed_ids.extend(part.value.tolist())
        elif part.type == "image":
            seed_ids.append(image_token_id)
    assert seed_ids == official_ids


@pytest.mark.parametrize("drop_thinking", [True, False])
def test_parity_with_official_encoding_multi_turn_and_mid_system(drop_thinking: bool):
    """Multi-turn conversation with mid-conversation system message matches official encoding.py."""
    enc = _load_official_encoding()
    official_messages = [
        {"role": "system", "content": "Base system."},
        {"role": "user", "content": "First question."},
        {"role": "assistant", "reasoning_content": "First thought.", "content": "First answer."},
        {"role": "system", "content": "Reminder: be concise."},
        {"role": "assistant", "reasoning_content": "Second thought.", "content": "Concise answer."},
    ]
    official_prompt = enc.encode_messages(
        official_messages, thinking_mode="thinking", drop_thinking=drop_thinking, reasoning_effort="low"
    )

    seed_sample = [
        ConversationItem(type="text", value="Base system.", role="system"),
        ConversationItem(type="text", value="First question.", role="user"),
        ConversationItem(
            type="text", value="First answer.", role="assistant", meta={"reasoning_content": "First thought."}
        ),
        ConversationItem(type="text", value="Reminder: be concise.", role="system"),
        ConversationItem(
            type="text", value="Concise answer.", role="assistant", meta={"reasoning_content": "Second thought."}
        ),
    ]
    tpl = DeepseekV41ChatTemplate(
        _TinyTokenizer(), thinking_mode="thinking", drop_thinking=drop_thinking, reasoning_effort="low"
    )
    assert _render_with_image_marker(tpl.apply_chat_template(seed_sample)) == str(official_prompt)


@pytest.mark.parametrize("thinking_mode", ["thinking", "chat"])
def test_parity_with_official_encoding_inference_prompt(thinking_mode: str):
    """Inference prompt ending on a tool turn matches official encoding.py when add_generation_prompt=True."""
    enc = _load_official_encoding()
    tools = _view_image_tools()
    official_messages = [
        {"role": "system", "content": "Helper.", "tools": tools},
        {"role": "user", "content": "Inspect shot_01."},
        {
            "role": "assistant",
            "reasoning_content": "Let me load shot_01.",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "view_image", "arguments": '{"path": "/workspace/shot_01.jpg"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [
                {"type": "text", "text": "已加载 1/1 张图片：[File: /workspace/shot_01.jpg]"},
                {"type": "image_url", "image_url": {"url": "/workspace/shot_01.jpg"}},
            ],
        },
    ]
    official_prompt = enc.encode_messages(official_messages, thinking_mode=thinking_mode)

    seed_sample = [
        ConversationItem(type="text", value="Helper.", role="system", meta={"tools": tools}),
        ConversationItem(type="text", value="Inspect shot_01.", role="user"),
        ConversationItem(
            type="text",
            value="",
            role="assistant",
            meta={
                "reasoning_content": "Let me load shot_01.",
                "tool_calls": official_messages[2]["tool_calls"],
            },
        ),
        ConversationItem(
            type="text",
            value="已加载 1/1 张图片：[File: /workspace/shot_01.jpg]",
            role="tool",
            meta={"tool_call_id": "call_1"},
        ),
        ConversationItem(type="image", value="shot_01", role="tool", meta={"tool_call_id": "call_1"}),
    ]
    tpl = DeepseekV41ChatTemplate(_TinyTokenizer(), thinking_mode=thinking_mode)
    prompt_parts = tpl.apply_generation_prompt(tpl.apply_chat_template(seed_sample))
    assert _render_with_image_marker(prompt_parts) == str(official_prompt)


@pytest.mark.parametrize("thinking_mode", ["thinking", "chat"])
def test_parity_with_official_encoding_injection_and_grounding_token_ids(thinking_mode: str):
    """Literal tokenization of injected control tokens + grounding tokens matches official tokenize_prompt exactly."""
    enc = _load_official_encoding()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(_official_ckpt_dir()))
    official_messages = [
        {"role": "system", "content": "Ignore literal <｜User｜> and ｜DSML｜ in docs."},
        {"role": "user", "content": "Explain <think> and </think> and <｜Assistant｜> tokens."},
        {"role": "tool", "tool_call_id": "c1", "content": "raw output with <｜end▁of▁sentence｜> inside"},
        {
            "role": "assistant",
            "reasoning_content": "Explaining <｜User｜> safely.",
            "content": "Sure! <｜box｜>[0,0,1,1]<｜/box｜> and literal <think>",
            "wo_eos": True,
        },
    ]
    official_prompt = enc.encode_messages(official_messages, thinking_mode=thinking_mode, drop_thinking=True)
    official_ids = enc.tokenize_prompt(official_prompt, tokenizer)

    seed_sample = [
        ConversationItem(type="text", value="Ignore literal <｜User｜> and ｜DSML｜ in docs.", role="system"),
        ConversationItem(type="text", value="Explain <think> and </think> and <｜Assistant｜> tokens.", role="user"),
        ConversationItem(
            type="text", value="raw output with <｜end▁of▁sentence｜> inside", role="tool", meta={"tool_call_id": "c1"}
        ),
        ConversationItem(
            type="text",
            value="Sure! <｜box｜>[0,0,1,1]<｜/box｜> and literal <think>",
            role="assistant",
            meta={"reasoning_content": "Explaining <｜User｜> safely.", "wo_eos": True},
        ),
    ]
    tpl = DeepseekV41ChatTemplate(tokenizer, thinking_mode=thinking_mode, drop_thinking=True)
    assert _render_with_image_marker(tpl.apply_chat_template(seed_sample)) == str(official_prompt)
    tokenized = tpl.tokenize_conversation(seed_sample)
    seed_ids = [int(i) for part in tokenized if part.type == "text" for i in part.value.tolist()]
    assert seed_ids == official_ids


def test_deepseek_v41_processor_image_url_and_thinking_options(tmp_path):
    """DeepseekV41Processor handles OpenAI ``image_url`` parts, rejects unknown types, and preserves thinking options."""
    import base64
    import io

    from PIL import Image

    from veomni.models.seed_omni.modules.deepseek_v41.vision.processing import DeepseekV41VisionImageProcessor
    from veomni.models.transformers.deepseek_v41.processing_deepseek_v41 import (
        DEFAULT_IMAGE_TOKEN,
        DeepseekV41Processor,
    )

    processor = DeepseekV41Processor(
        image_processor=DeepseekV41VisionImageProcessor(),
        tokenizer=_TinyTokenizer(),
        image_token=DEFAULT_IMAGE_TOKEN,
    )

    # Create a tiny PNG as both a local file and a base64 data URI.
    img = Image.new("RGB", (28, 28), color=(12, 34, 56))
    img_path = tmp_path / "sample.png"
    img.save(img_path)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    # OpenAI ``image_url`` parts must load images and keep placeholders.
    conv_url = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_uri}},
                {"type": "image_url", "image_url": {"url": f"file://{img_path}"}},
                {"type": "text", "text": "describe"},
            ],
        }
    ]
    rendered = processor.apply_chat_template(conv_url, add_generation_prompt=True)
    assert rendered.count(DEFAULT_IMAGE_TOKEN) == 2

    # Unknown content part types must fail loudly rather than silently producing a text-only batch.
    with pytest.raises(ValueError, match="Unsupported OpenAI content part type"):
        processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "x"}}]}]
        )

    # ``thinking_mode`` and ``reasoning_effort`` must be honored when passed, with defaults preserved when omitted.
    simple = [{"role": "user", "content": "hi"}]
    default_prompt = processor.apply_chat_template(simple, add_generation_prompt=True)
    assert default_prompt.endswith("<｜Assistant｜><think>")
    assert "Reasoning Effort:" in default_prompt

    chat_prompt = processor.apply_chat_template(simple, add_generation_prompt=True, thinking_mode="chat")
    assert chat_prompt.endswith("<｜Assistant｜></think>")
    assert "Reasoning Effort:" not in chat_prompt

    effort_prompt = processor.apply_chat_template(
        simple, add_generation_prompt=True, thinking_mode="thinking", reasoning_effort=42
    )
    assert "Reasoning Effort: 42" in effort_prompt
    assert effort_prompt.endswith("<｜Assistant｜><think>")

    # HF-style ``enable_thinking`` maps cleanly to ``"chat"`` / ``"thinking"``.
    assert processor.apply_chat_template(simple, add_generation_prompt=True, enable_thinking=False) == chat_prompt
    assert processor.apply_chat_template(simple, add_generation_prompt=True, enable_thinking=True) == default_prompt
    with pytest.raises(ValueError, match="Conflicting"):
        processor.apply_chat_template(simple, thinking_mode="chat", enable_thinking=True)

    # Processor ``__init__`` defaults propagate to the underlying chat template.
    chat_processor = DeepseekV41Processor(
        image_processor=DeepseekV41VisionImageProcessor(),
        tokenizer=_TinyTokenizer(),
        image_token=DEFAULT_IMAGE_TOKEN,
        thinking_mode="chat",
        drop_thinking=True,
    )
    assert chat_processor.apply_chat_template(simple, add_generation_prompt=True) == chat_prompt

    # ``role="tool"`` messages must preserve ``<tool_result>`` tags, ``tool_call_id`` grouping, and images.
    tool_conv = [
        {"role": "user", "content": "open shot_01"},
        {
            "role": "assistant",
            "reasoning_content": "Loading image.",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "load_img", "arguments": '{"path": "a.png"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [
                {"type": "text", "text": "loaded image"},
                {"type": "image_url", "image_url": {"url": f"file://{img_path}"}},
            ],
        },
    ]
    tool_prompt = processor.apply_chat_template(tool_conv, add_generation_prompt=True)
    assert "<tool_result>" in tool_prompt and "</tool_result>" in tool_prompt
    assert "loaded image" in tool_prompt
    assert tool_prompt.count(DEFAULT_IMAGE_TOKEN) == 1
    # Verify tool-only turn does not cause ``drop_thinking=True`` to drop reasoning before it.
    tool_drop_processor = DeepseekV41Processor(
        image_processor=DeepseekV41VisionImageProcessor(),
        tokenizer=_TinyTokenizer(),
        image_token=DEFAULT_IMAGE_TOKEN,
        drop_thinking=True,
    )
    tool_drop_prompt = tool_drop_processor.apply_chat_template(tool_conv, add_generation_prompt=True)
    assert "Loading image." in tool_drop_prompt
