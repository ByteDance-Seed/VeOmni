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

"""InSight-doc multimodal tool-use SFT preprocessor (``insight_doc``).

Consumes model-agnostic OpenAI-shaped conversations with ``system`` / ``user`` /
``assistant`` / ``tool`` turns and paired media lists (``images``, ``videos``,
``audios``):

.. code-block:: json

    {
      "source_name": "insight_doc",
      "conversations": [
        {"role": "system", "content": "...", "tools": [{"type": "function", "function": {...}}]},
        {"role": "user", "content": [{"type": "text", "text": "Image 0:"}, {"type": "image"}, {"type": "text", "text": "What is the JOB NO.?"}]},
        {"role": "assistant", "content": "I will zoom in.", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "image_zoom_in_tool", "arguments": "{...}"}}]},
        {"role": "tool", "tool_call_id": "call_0", "content": [{"type": "text", "text": "Image 1:"}, {"type": "image"}]},
        {"role": "assistant", "content": "The JOB NO. is 7301275."}
      ],
      "images": ["<raw_page_bytes>", "<cropped_zoom_bytes>"]
    }

Tool definitions (``tools``), tool calls (``tool_calls``), reasoning chains
(``reasoning_content``), tool call IDs (``tool_call_id``), and optional
``thinking_mode`` / ``reasoning_effort`` / ``response_format`` / ``loss_mask`` /
``wo_eos`` fields ride on each ``ConversationItem.meta`` so downstream model
chat templates (e.g. ``DeepseekV41ChatTemplate``) render them in the model's
native wire format.
"""

from __future__ import annotations

from typing import Any

from ....models.seed_omni.utils.conversation import _IMG_TAG_KEY, VALID_ROLES
from .registry import SEED_OMNI_PREPROCESSOR_REGISTRY


_MEDIA_COLUMNS = (
    ("image", "images"),
    ("video", "videos"),
    ("audio", "audios"),
)

_SHARED_META_KEYS = ("thinking_mode", "reasoning_effort")
_SYSTEM_META_KEYS = ("tools", "response_format", *_SHARED_META_KEYS)
_ASSISTANT_META_KEYS = ("tool_calls", "reasoning_content", "loss_mask", "wo_eos", *_SHARED_META_KEYS)


def _extract_meta(message: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: message[key] for key in keys if message.get(key) is not None}


def _normalize_blocks(content: Any, *, split_image_tag: bool = True) -> list[dict[str, Any]]:
    """Normalize a message's ``content`` into a list of OpenAI-shaped content dicts."""
    if content is None:
        return []
    if isinstance(content, str):
        if not split_image_tag or "<image>" not in content:
            return [{"type": "text", "text": content}] if content else []
        blocks: list[dict[str, Any]] = []
        segments = content.split("<image>")
        for idx, seg in enumerate(segments):
            cleaned = seg.strip("\n")
            if cleaned:
                blocks.append({"type": "text", "text": cleaned})
            if idx < len(segments) - 1:
                blocks.append({"type": "image"})
        return blocks
    if isinstance(content, list):
        return list(content)
    raise ValueError(f"insight_doc: unsupported message content type {type(content).__name__!r}")


def _make_tuple(item_type: str, value: Any, meta: dict[str, Any]) -> tuple:
    return (item_type, value, meta) if meta else (item_type, value)


@SEED_OMNI_PREPROCESSOR_REGISTRY.register("insight_doc")
def insight_doc_preprocess(
    conversations: Any,
    example: dict[str, Any],
    **kwargs: Any,
) -> tuple[list[list[Any]], dict[str, list[Any]]]:
    """Normalize an InSight-doc OpenAI multimodal tool-use row into ``(constructed, media_refs)``."""
    del kwargs
    top_tools = None
    if isinstance(conversations, dict):
        top_tools = conversations.get("tools")
        messages = conversations.get("messages")
    else:
        messages = conversations
    if not isinstance(messages, list) or not messages:
        raise ValueError("insight_doc: conversations must be a non-empty list of messages.")

    if top_tools is None:
        top_tools = example.get("tools")

    messages = [dict(msg) for msg in messages]
    if top_tools and not any(msg.get("tools") for msg in messages):
        if messages[0].get("role") == "system":
            messages[0]["tools"] = top_tools
        else:
            synthetic_system: dict[str, Any] = {
                "role": "system",
                "content": "",
                "tools": top_tools,
                **_extract_meta(messages[0], _SHARED_META_KEYS),
            }
            messages.insert(0, synthetic_system)

    constructed: list[list[Any]] = []
    media_counts: dict[str, int] = {"image": 0, "video": 0, "audio": 0}

    for msg in messages:
        role = msg.get("role")
        if role not in VALID_ROLES:
            raise ValueError(f"insight_doc: unsupported role {role!r}; expected one of {VALID_ROLES}.")

        blocks = _normalize_blocks(msg.get("content"), split_image_tag=(role != "system"))

        if role == "system":
            meta = _extract_meta(msg, _SYSTEM_META_KEYS)
            text_parts = []
            for block in blocks:
                if block.get("type") != "text":
                    raise ValueError(f"insight_doc: system turns carry text only, got {block.get('type')!r}.")
                text_parts.append(str(block.get("text") or ""))
            constructed.append(["system", _make_tuple("text", "\n\n".join(text_parts), meta)])
            continue

        if role == "assistant":
            meta = _extract_meta(msg, _ASSISTANT_META_KEYS)
            turn: list[Any] = ["assistant"]
            if not blocks:
                turn.append(_make_tuple("text", "", meta))
            elif all(block.get("type") == "text" for block in blocks):
                text_value = "\n\n".join(str(block.get("text") or "") for block in blocks)
                turn.append(_make_tuple("text", text_value, meta))
            else:
                meta_attached = False
                for block in blocks:
                    btype = block.get("type")
                    if btype == "text":
                        item_meta = dict(meta) if not meta_attached else {}
                        meta_attached = True
                        turn.append(_make_tuple("text", str(block.get("text") or ""), item_meta))
                    elif btype in ("image", "image_url"):
                        item_meta = {_IMG_TAG_KEY: "gen"}
                        if not meta_attached and meta:
                            item_meta.update(meta)
                            meta_attached = True
                        turn.append(_make_tuple("image", None, item_meta))
                        media_counts["image"] += 1
                    elif btype in ("video", "audio"):
                        item_meta = dict(meta) if not meta_attached else {}
                        meta_attached = True
                        turn.append(_make_tuple(btype, None, item_meta))
                        media_counts[btype] += 1
                    else:
                        raise ValueError(f"insight_doc: unsupported assistant content block {btype!r}.")
                if not meta_attached and meta:
                    turn.append(_make_tuple("text", "", meta))
            constructed.append(turn)
            continue

        # role in ("user", "tool")
        base_meta: dict[str, Any] = _extract_meta(msg, _SHARED_META_KEYS)
        if role == "tool" and msg.get("tool_call_id"):
            base_meta["tool_call_id"] = str(msg["tool_call_id"])

        turn = [role]
        if not blocks:
            turn.append(_make_tuple("text", "", dict(base_meta)))
        else:
            for block_idx, block in enumerate(blocks):
                btype = block.get("type")
                # tool_call_id stamps every item in the tool turn so the template
                # groups all items of one tool call into a single <tool_result>;
                # sample-level overrides only need to ride on the first item.
                item_meta: dict[str, Any] = {}
                if role == "tool" and "tool_call_id" in base_meta:
                    item_meta["tool_call_id"] = base_meta["tool_call_id"]
                if block_idx == 0:
                    for key in _SHARED_META_KEYS:
                        if key in base_meta:
                            item_meta[key] = base_meta[key]

                if btype == "text":
                    turn.append(_make_tuple("text", str(block.get("text") or ""), item_meta))
                elif btype in ("image", "image_url"):
                    item_meta[_IMG_TAG_KEY] = "und"
                    turn.append(_make_tuple("image", None, item_meta))
                    media_counts["image"] += 1
                elif btype in ("video", "audio"):
                    turn.append(_make_tuple(btype, None, item_meta))
                    media_counts[btype] += 1
                else:
                    raise ValueError(f"insight_doc: unsupported {role} content block {btype!r}.")
        constructed.append(turn)

    media_refs: dict[str, list[Any]] = {}
    for modality, column in _MEDIA_COLUMNS:
        expected = media_counts[modality]
        refs = list(example.get(column) or [])
        if expected != len(refs):
            raise ValueError(
                f"insight_doc: sample has {expected} {modality} placeholder(s) "
                f"but carries {len(refs)} item(s) in '{column}'."
            )
        if refs:
            media_refs[modality] = refs

    return constructed, media_refs


__all__ = ["insight_doc_preprocess"]
