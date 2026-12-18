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

"""DeepSeek-V4.1 chat template.

The released checkpoint ships no ``chat_template.json``: the wire format lives
in ``encoding/encoding.py``. This file ports that wire format to the SeedOmni
``ConversationItem`` carrier — special markers, DSML tool-call tags, numeric
reasoning-effort prefix, thinking-mode transitions, and merged multimodal
``role="tool"`` ``<tool_result>...</tool_result>`` blocks.

Two deliberate differences from the released encoder, both consequences of the
carrier rather than choices about the format:

* **Images and audio are items, not text placeholders.** ``encoding.py``
  replaces image blocks with ``<｜deepseek_image｜>`` for a downstream processor
  to expand. Here the sibling vision / audio modules produce the media spans, so
  media items pass through verbatim (keeping their ``role``, including
  ``role="tool"``) and contribute no text tokens.

* **Turns come from item roles.** Consecutive ``user`` and ``tool`` items merge
  into one ``<｜User｜>`` turn exactly as ``merge_tool_messages`` does. Each
  ``role="tool"`` group is wrapped in ``<tool_result>...</tool_result>``;
  adjacent blocks both inside ``<tool_result>`` and at the top level of
  ``<｜User｜>`` are joined with ``"\\n\\n"``.

Tool definitions, tool calls, reasoning content, and tool call IDs ride on
``item.meta`` (``tools`` / ``tool_calls`` / ``reasoning_content`` /
``tool_call_id``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from ....utils.conversation import ConversationItem
from ...text_encoder.chat_template import TextEncoderChatTemplate


BOS_TOKEN = "<｜begin▁of▁sentence｜>"
EOS_TOKEN = "<｜end▁of▁sentence｜>"
THINKING_START_TOKEN = "<think>"
THINKING_END_TOKEN = "</think>"
DSML_TOKEN = "｜DSML｜"

SYSTEM_SP_TOKEN = "<｜System｜>"
USER_SP_TOKEN = "<｜User｜>"
ASSISTANT_SP_TOKEN = "<｜Assistant｜>"

# Leading-space tag names are not a typo: V4.1 uses
# "<｜DSML｜ calls>" / "<｜DSML｜ invoke>" / "<｜DSML｜ parameter>".
TOOL_CALLS_BLOCK_NAME = " calls"
TOOL_CALL_TAG_NAME = " invoke"
TOOL_PARAMETER_TAG_NAME = " parameter"

TOOL_CALL_TEMPLATE = '<{dsml}{tag} name="{name}">\n{arguments}\n</{dsml}{tag}>'
TOOL_CALLS_TEMPLATE = "<{dsml}{block}>\n{tool_calls}\n</{dsml}{block}>"
TOOL_PARAMETER_TEMPLATE = '<{dsml}{tag} name="{key}" string="{is_str}">{value}</{dsml}{tag}>'
TOOL_OUTPUT_START = "<tool_result>"
TOOL_OUTPUT_END = "</tool_result>"

RESPONSE_FORMAT_TEMPLATE = (
    "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}"
)

REASONING_EFFORT_TEMPLATE = (
    "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
)
REASONING_EFFORT_MAPPINGS: dict[str, int] = {"low": 50, "high": 75, "max": 100}
DEFAULT_REASONING_EFFORT = "high"

TOOLS_TEMPLATE = """## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<{dsml}{block}>" block like the following:

<{dsml}{block}>
<{dsml}{tag} name="$TOOL_NAME">
<{dsml}{param} name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{dsml}{param}>
...
</{dsml}{tag}>
<{dsml}{tag} name="$TOOL_NAME2">
...
</{dsml}{tag}>
</{dsml}{block}>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by {think_start}), you MUST output your complete reasoning inside {think_start}...{think_end} BEFORE any tool calls or final response.

Otherwise, output directly after {think_end} with tool calls or final response.

### Available Tool Schemas

{tool_schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"""


def to_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps(value, ensure_ascii=True)


def split_tool_name(name: str, namespace: str | None = None) -> tuple[str | None, str]:
    """Split ``namespace::name``, refusing a qualifier that contradicts ``namespace``."""
    prefix, separator, bare_name = name.partition("::")
    if separator:
        if namespace not in (None, prefix):
            raise ValueError(f"Conflicting tool namespaces: {namespace} != {prefix}")
        namespace, name = prefix, bare_name
    if "::" in name or (namespace is not None and "::" in namespace):
        raise ValueError(f"Tool name / namespace must not contain '::': {namespace}::{name}")
    return namespace, name


def tool_name_for_encoding(tool: dict[str, Any]) -> str:
    namespace = tool.get("namespace")
    if isinstance(namespace, dict):
        namespace = namespace["name"]
    namespace, name = split_tool_name(tool["name"], namespace)
    return name if namespace is None else f"{namespace}::{name}"


def tools_from_openai_format(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten OpenAI ``{"function": {...}}`` wrappers into namespace-qualified defs."""
    functions = []
    for tool in tools:
        function = dict(tool["function"])
        if tool.get("namespace") is not None:
            function["namespace"] = tool["namespace"]
        function["name"] = tool_name_for_encoding(function)
        namespace = function.pop("namespace", None)
        if isinstance(namespace, dict) and namespace.get("description"):
            function["description"] = namespace["description"] + "\n" + (function.get("description") or "")
        functions.append(function)
    return functions


def tool_calls_from_openai_format(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    calls = []
    for tool_call in tool_calls:
        function = tool_call["function"]
        namespace, name = split_tool_name(function["name"], tool_call.get("namespace") or function.get("namespace"))
        call = {"name": name, "arguments": function["arguments"]}
        if namespace is not None:
            call["namespace"] = namespace
        calls.append(call)
    return calls


def render_tools(tools: list[dict[str, Any]]) -> str:
    return TOOLS_TEMPLATE.format(
        tool_schemas="\n".join(to_json(tool) for tool in tools),
        dsml=DSML_TOKEN,
        block=TOOL_CALLS_BLOCK_NAME,
        tag=TOOL_CALL_TAG_NAME,
        param=TOOL_PARAMETER_TAG_NAME,
        think_start=THINKING_START_TOKEN,
        think_end=THINKING_END_TOKEN,
    )


def encode_arguments_to_dsml(tool_call: dict[str, Any]) -> str:
    """One ``<｜DSML｜ parameter>`` row per argument, JSON-encoding non-strings.

    Arguments arrive as a dict, a JSON string, or a double-encoded JSON string.
    Unwraps up to two levels and falls back to a single ``arguments`` key,
    matching the released encoder.
    """
    arguments = tool_call["arguments"]
    if not isinstance(arguments, dict):
        for _ in range(2):
            if not isinstance(arguments, str):
                break
            try:
                arguments = json.loads(arguments)
            except (TypeError, ValueError):
                break
        if not isinstance(arguments, dict):
            arguments = {"arguments": tool_call["arguments"]}

    return "\n".join(
        TOOL_PARAMETER_TEMPLATE.format(
            dsml=DSML_TOKEN,
            tag=TOOL_PARAMETER_TAG_NAME,
            key=key,
            is_str="true" if isinstance(value, str) else "false",
            value=value if isinstance(value, str) else to_json(value),
        )
        for key, value in arguments.items()
    )


def render_reasoning_effort(effort: str | int | None) -> str:
    """Numeric effort prefix emitted at turn 0 when ``thinking_mode == 'thinking'``."""
    if effort is None:
        effort = DEFAULT_REASONING_EFFORT
    if isinstance(effort, str):
        if effort not in REASONING_EFFORT_MAPPINGS:
            raise ValueError(
                f"Invalid reasoning effort {effort!r}: expected an int in [1, 100] or one of "
                f"{list(REASONING_EFFORT_MAPPINGS)}."
            )
        effort = REASONING_EFFORT_MAPPINGS[effort]
    elif not isinstance(effort, int) or isinstance(effort, bool) or not 1 <= effort <= 100:
        raise ValueError(f"Invalid reasoning effort {effort!r}: expected an int in [1, 100].")
    return REASONING_EFFORT_TEMPLATE.format(budget=effort)


@dataclass
class _Turn:
    """One logical turn as the template sees it (consecutive ``user``/``tool`` merge into ``user``)."""

    role: str
    items: list[ConversationItem]


class DeepseekV41ChatTemplate(TextEncoderChatTemplate):
    """DeepSeek-V4.1 wire format over ``ConversationItem`` rows.

    ``thinking_mode``, ``reasoning_effort``, and ``drop_thinking`` are
    template-level defaults matching the released ``encoding.py``; a sample may
    override ``thinking_mode`` / ``reasoning_effort`` via the first item's
    ``meta``.
    """

    def __init__(
        self,
        tokenizer: Any,
        thinking_mode: str = "thinking",
        reasoning_effort: str | int | None = None,
        drop_thinking: bool = True,
    ):
        super().__init__(tokenizer)
        if thinking_mode not in ("chat", "thinking"):
            raise ValueError(f"thinking_mode must be 'chat' or 'thinking', got {thinking_mode!r}")
        self.thinking_mode = thinking_mode
        self.reasoning_effort = reasoning_effort
        self.drop_thinking = bool(drop_thinking)

    # ── Turn assembly ─────────────────────────────────────────────────────────

    @staticmethod
    def _group_turns(sample: list[ConversationItem]) -> tuple[list[_Turn], list[ConversationItem]]:
        """Group consecutive items into turns; consecutive ``user`` and ``tool`` items merge into one ``user`` turn."""
        turns: list[_Turn] = []
        dummies: list[ConversationItem] = []
        for item in sample:
            if item.is_dummy:
                dummies.append(item)
                continue
            turn_role = "user" if item.role in ("user", "tool") else item.role
            if turns and turns[-1].role == turn_role:
                turns[-1].items.append(item)
            else:
                turns.append(_Turn(role=turn_role, items=[item]))
        return turns, dummies

    @staticmethod
    def _last_user_turn(turns: list[_Turn]) -> int:
        """Index of the last user turn (mid-conversation ``system`` counts; tool-only turns do not)."""
        for index in range(len(turns) - 1, -1, -1):
            turn = turns[index]
            if turn.role == "system" and index > 0:
                return index
            if turn.role == "user" and any(item.role == "user" for item in turn.items):
                return index
        return -1

    def _sample_options(self, sample: list[ConversationItem]) -> tuple[str, str | int | None, bool]:
        """Per-sample ``(thinking_mode, reasoning_effort, has_override)``, from the first non-dummy item's meta."""
        thinking_mode, effort = self.thinking_mode, self.reasoning_effort
        has_mode_override = False
        for item in sample:
            if item.is_dummy:
                continue
            if "thinking_mode" in item.meta:
                thinking_mode = item.meta["thinking_mode"]
                has_mode_override = True
            effort = item.meta.get("reasoning_effort", effort)
            break
        if thinking_mode not in ("chat", "thinking"):
            raise ValueError(f"thinking_mode must be 'chat' or 'thinking', got {thinking_mode!r}")
        return thinking_mode, effort, has_mode_override

    @staticmethod
    def _turn_thinking_mode(turn: _Turn, default_thinking_mode: str) -> str:
        """Per-turn ``thinking_mode`` override (``"chat"`` or ``"thinking"``), or ``default_thinking_mode``."""
        mode = turn.items[0].meta.get("thinking_mode", default_thinking_mode)
        if mode not in ("chat", "thinking"):
            raise ValueError(f"thinking_mode must be 'chat' or 'thinking', got {mode!r}")
        return mode

    @staticmethod
    def _coalesce_text_parts(parts: list[ConversationItem]) -> list[ConversationItem]:
        """Merge adjacent ``text`` items sharing ``(role, loss_mask)`` before BPE tokenization.

        ``<tool_result>`` / ``</tool_result>`` and ``"\\n\\n"`` separators are
        ordinary text (not special tokens), so tokenizing fragments separately
        can split BPE merges differently from ``encoding.py``.
        """
        coalesced: list[ConversationItem] = []
        for part in parts:
            if (
                coalesced
                and not part.is_dummy
                and not coalesced[-1].is_dummy
                and coalesced[-1].type == "text"
                and part.type == "text"
                and coalesced[-1].role == part.role
                and coalesced[-1].meta.get("loss_mask") == part.meta.get("loss_mask")
            ):
                coalesced[-1].value = str(coalesced[-1].value) + str(part.value)
                continue
            coalesced.append(part)
        return coalesced

    # ── Templating ────────────────────────────────────────────────────────────

    def apply_chat_template(
        self,
        sample: list[ConversationItem],
        *,
        thinking_mode: str | None = None,
        reasoning_effort: str | int | None = None,
    ) -> list[ConversationItem]:
        turns, dummies = self._group_turns(sample)
        resolved_mode, resolved_effort, has_mode_override = self._sample_options(sample)
        if thinking_mode is not None:
            if thinking_mode not in ("chat", "thinking"):
                raise ValueError(f"thinking_mode must be 'chat' or 'thinking', got {thinking_mode!r}")
            resolved_mode = thinking_mode
            has_mode_override = True
        if reasoning_effort is not None:
            resolved_effort = reasoning_effort
        last_user = self._last_user_turn(turns)

        has_tools = any(item.meta.get("tools") for turn in turns for item in turn.items)
        drop_thinking = self.drop_thinking and not has_tools

        prefix = BOS_TOKEN
        if resolved_mode == "thinking":
            prefix += SYSTEM_SP_TOKEN + render_reasoning_effort(resolved_effort)
        elif turns and turns[0].role == "system":
            prefix += SYSTEM_SP_TOKEN
        prefix_meta = {"thinking_mode": resolved_mode} if has_mode_override else None
        out: list[ConversationItem] = [
            self._build_conversation_item("text", prefix, "user", loss_mask=0, meta=prefix_meta)
        ]

        for index, turn in enumerate(turns):
            if turn.role == "system":
                out.extend(self._render_system(turn, index))
            elif turn.role == "user":
                out.extend(self._render_user(turn))
            elif turn.role == "assistant":
                out.extend(self._render_assistant(turn, index, last_user, resolved_mode, drop_thinking))
            else:
                raise ValueError(f"DeepSeek-V4.1 text encoder got an unknown role {turn.role!r}")

        out = self._coalesce_text_parts(out)
        out.extend(dummies)
        return out

    def tokenize_conversation(
        self,
        sample: list[ConversationItem],
        *,
        add_generation_prompt: bool = False,
        generation_kwargs: dict[str, Any] | None = None,
    ) -> list[ConversationItem]:
        """Apply chat template, optional generation prompt, tokenize, and merge.

        Forwards ``generation_kwargs`` overrides (``thinking_mode``,
        ``reasoning_effort``) into :meth:`apply_chat_template` so the turn-0
        reasoning-effort prefix and the trailing assistant header always agree.
        """
        gen_kwargs = generation_kwargs or {}
        parts = self.apply_chat_template(
            sample,
            thinking_mode=gen_kwargs.get("thinking_mode"),
            reasoning_effort=gen_kwargs.get("reasoning_effort"),
        )
        if add_generation_prompt:
            parts = self.apply_generation_prompt(parts, generation_kwargs=generation_kwargs)
        self.tokenize(parts)
        return self.merge_text_embeds(parts)

    def _render_system(self, turn: _Turn, index: int) -> list[ConversationItem]:
        # Turn 0's `<｜System｜>` is already in the prefix; a mid-conversation
        # system message carries its own.
        text = SYSTEM_SP_TOKEN if index > 0 else ""
        for item in turn.items:
            if item.type != "text":
                raise ValueError(f"system turns carry text only, got {item.type!r}")
            text += str(item.value)
        first = turn.items[0]
        tools = first.meta.get("tools")
        if tools:
            text += "\n\n" + render_tools(tools_from_openai_format(tools))
        response_format = first.meta.get("response_format")
        if response_format:
            text += "\n\n" + RESPONSE_FORMAT_TEMPLATE.format(schema=to_json(response_format))
        return [self._build_conversation_item("text", text, "user", loss_mask=0)]

    @staticmethod
    def _split_user_turn_blocks(items: list[ConversationItem]) -> list[tuple[str, list[ConversationItem]]]:
        """Split a merged user/tool turn into top-level ``('user', [item])`` and ``('tool', [...])`` blocks.

        Consecutive ``role="tool"`` items stay in one ``<tool_result>`` unless
        an adjacent ``role="tool"`` item carries a different non-empty
        ``tool_call_id``. Order is preserved strictly without reordering.
        """
        blocks: list[tuple[str, list[ConversationItem]]] = []
        current_tool_call_id: str | None = None
        for item in items:
            if item.role == "tool":
                call_id = item.meta.get("tool_call_id") or None
                if (
                    blocks
                    and blocks[-1][0] == "tool"
                    and not (
                        call_id is not None and current_tool_call_id is not None and call_id != current_tool_call_id
                    )
                ):
                    blocks[-1][1].append(item)
                    if current_tool_call_id is None and call_id is not None:
                        current_tool_call_id = call_id
                else:
                    blocks.append(("tool", [item]))
                    current_tool_call_id = call_id
            else:
                blocks.append(("user", [item]))
                current_tool_call_id = None
        return blocks

    def _emit_input_item(self, item: ConversationItem) -> ConversationItem:
        if item.type == "text":
            return self._build_conversation_item("text", str(item.value), "user", loss_mask=0)
        if item.type in ("image", "audio"):
            # Passed through verbatim: the sibling media encoder owns the span.
            return item
        raise ValueError(f"DeepSeek-V4.1 {item.role} turns support text/image/audio, got {item.type!r}")

    def _render_user(self, turn: _Turn) -> list[ConversationItem]:
        out: list[ConversationItem] = [self._build_conversation_item("text", USER_SP_TOKEN, "user", loss_mask=0)]
        blocks = self._split_user_turn_blocks(turn.items)
        for block_idx, (kind, block_items) in enumerate(blocks):
            if block_idx > 0:
                out.append(self._build_conversation_item("text", "\n\n", "user", loss_mask=0))
            if kind == "user":
                out.append(self._emit_input_item(block_items[0]))
            else:
                out.append(self._build_conversation_item("text", TOOL_OUTPUT_START, "user", loss_mask=0))
                for item_idx, item in enumerate(block_items):
                    if item_idx > 0:
                        out.append(self._build_conversation_item("text", "\n\n", "user", loss_mask=0))
                    out.append(self._emit_input_item(item))
                out.append(self._build_conversation_item("text", TOOL_OUTPUT_END, "user", loss_mask=0))
        return out

    def _render_assistant(
        self,
        turn: _Turn,
        index: int,
        last_user: int,
        thinking_mode: str,
        drop_thinking: bool,
    ) -> list[ConversationItem]:
        first = turn.items[0]
        content = "".join(str(item.value) for item in turn.items if item.type == "text")
        effective_mode = self._turn_thinking_mode(turn, thinking_mode)
        keep_thinking = effective_mode == "thinking" and (not drop_thinking or index > last_user)

        header = ASSISTANT_SP_TOKEN + (THINKING_START_TOKEN if keep_thinking else THINKING_END_TOKEN)

        body = ""
        if keep_thinking:
            body += str(first.meta.get("reasoning_content") or "") + THINKING_END_TOKEN
        body += content

        tool_calls = first.meta.get("tool_calls")
        if tool_calls:
            calls = tool_calls_from_openai_format(tool_calls)
            rendered = "\n".join(
                TOOL_CALL_TEMPLATE.format(
                    dsml=DSML_TOKEN,
                    tag=TOOL_CALL_TAG_NAME,
                    name=tool_name_for_encoding(call),
                    arguments=encode_arguments_to_dsml(call),
                )
                for call in calls
            )
            body += "\n\n" + TOOL_CALLS_TEMPLATE.format(
                dsml=DSML_TOKEN, tool_calls=rendered, block=TOOL_CALLS_BLOCK_NAME
            )

        if not first.meta.get("wo_eos", False):
            body += EOS_TOKEN
        loss_mask = int(first.meta.get("loss_mask", 1))
        return [
            self._build_conversation_item("text", header, "assistant", loss_mask=0),
            self._build_conversation_item("text", body, "assistant", loss_mask=loss_mask),
        ]

    def tokenize(self, parts: list[ConversationItem]) -> None:
        """The base tokenize, plus a surviving copy of the ids in ``meta``.

        ``encode`` overwrites each text item's ``value`` with its embedding, so
        after it runs the ids are gone from the carrier. The n-gram node needs
        them — it hashes token ids, not embeddings — and DAG execution does not
        guarantee the n-gram node runs before the text encoder.
        """
        super().tokenize(parts)
        for part in parts:
            if part.type == "text":
                part.meta["input_ids"] = part.value.detach().clone()

    @staticmethod
    def merge_text_embeds(parts: list[ConversationItem]) -> list[ConversationItem]:
        """The base merge, keeping the stashed ids in step with ``value``."""
        merged = TextEncoderChatTemplate.merge_text_embeds(parts)
        for part in merged:
            if part.type == "text" and "input_ids" in part.meta:
                part.meta["input_ids"] = part.value.detach().clone()
        return merged

    def apply_generation_prompt(
        self,
        sample: list[ConversationItem],
        *,
        generation_kwargs: dict[str, Any] | None = None,
    ) -> list[ConversationItem]:
        """Append ``<｜Assistant｜><think>`` (thinking) or ``<｜Assistant｜></think>`` (chat) for inference."""
        thinking_mode = (generation_kwargs or {}).get("thinking_mode")
        if thinking_mode is None:
            for item in sample:
                if not item.is_dummy and "thinking_mode" in item.meta:
                    thinking_mode = item.meta["thinking_mode"]
                    break
            else:
                thinking_mode = self.thinking_mode
        if thinking_mode not in ("chat", "thinking"):
            raise ValueError(f"thinking_mode must be 'chat' or 'thinking', got {thinking_mode!r}")

        header = ASSISTANT_SP_TOKEN + (THINKING_START_TOKEN if thinking_mode == "thinking" else THINKING_END_TOKEN)
        header_item = self._build_conversation_item("text", header, "assistant", loss_mask=0)
        insert_at = len(sample)
        while insert_at > 0 and sample[insert_at - 1].is_dummy:
            insert_at -= 1
        return [*sample[:insert_at], header_item, *sample[insert_at:]]


__all__ = [
    "ASSISTANT_SP_TOKEN",
    "BOS_TOKEN",
    "EOS_TOKEN",
    "SYSTEM_SP_TOKEN",
    "THINKING_END_TOKEN",
    "THINKING_START_TOKEN",
    "TOOL_OUTPUT_END",
    "TOOL_OUTPUT_START",
    "USER_SP_TOKEN",
    "DeepseekV41ChatTemplate",
    "encode_arguments_to_dsml",
    "render_reasoning_effort",
    "render_tools",
]
