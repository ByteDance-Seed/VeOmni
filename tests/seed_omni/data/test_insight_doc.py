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

"""Tests for ``insight_doc``, ``insight_doc_to_parquet``, ``seedomni_transform``, and ``sp_shard``."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.seed_omni.preprocess import SEED_OMNI_PREPROCESSOR_REGISTRY, conv_preprocess
from veomni.data.seed_omni.seedomni_transform import process_seedomni_example
from veomni.models.seed_omni.modules.base.sp_shard import modality_groups
from veomni.models.seed_omni.utils.conversation import _IMG_TAG_KEY, ConversationItem


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _load_converter_module():
    script = Path(__file__).resolve().parents[3] / "scripts/multimodal/convert_data/insight_doc_to_parquet.py"
    spec = importlib.util.spec_from_file_location("insight_doc_to_parquet", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _sample_tools() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "image_zoom_in_tool",
                "description": "Zoom in on a region.",
                "parameters": {
                    "type": "object",
                    "properties": {"bbox_2d": {"type": "array"}, "img_idx": {"type": "number"}},
                    "required": ["bbox_2d", "img_idx"],
                },
            },
        }
    ]


def test_insight_doc_registered_and_parses_multiturn_tool_images():
    assert "insight_doc" in SEED_OMNI_PREPROCESSOR_REGISTRY

    img0, img1 = _png_bytes((255, 0, 0)), _png_bytes((0, 255, 0))
    conversations = [
        {"role": "system", "content": "Be helpful.", "tools": _sample_tools()},
        {
            "role": "user",
            "content": [{"type": "text", "text": "Image 0:"}, {"type": "image"}, {"type": "text", "text": "Job no?"}],
        },
        {
            "role": "assistant",
            "content": "Let me zoom in.",
            "reasoning_content": "Need a closer look.",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {
                        "name": "image_zoom_in_tool",
                        "arguments": '{"bbox_2d": [0, 0, 10, 10], "img_idx": 0}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_0",
            "content": [{"type": "text", "text": "Image 1:"}, {"type": "image"}],
        },
        {"role": "assistant", "content": "7301275."},
    ]

    constructed, media_refs = conv_preprocess("insight_doc", conversations, {"images": [img0, img1]})
    assert [turn[0] for turn in constructed] == ["system", "user", "assistant", "tool", "assistant"]
    assert constructed[0][1][2]["tools"] == _sample_tools()
    assert constructed[1][2] == ("image", None, {_IMG_TAG_KEY: "und"})
    assert constructed[2][1][2]["tool_calls"] == conversations[2]["tool_calls"]
    assert constructed[2][1][2]["reasoning_content"] == "Need a closer look."
    # Both text and image items in the tool turn carry tool_call_id.
    assert constructed[3][1] == ("text", "Image 1:", {"tool_call_id": "call_0"})
    assert constructed[3][2] == ("image", None, {"tool_call_id": "call_0", _IMG_TAG_KEY: "und"})
    assert media_refs == {"image": [img0, img1]}


def test_insight_doc_rejects_mismatched_image_count():
    conversations = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "q"}]},
        {"role": "tool", "tool_call_id": "c0", "content": [{"type": "image"}]},
        {"role": "assistant", "content": "a"},
    ]
    with pytest.raises(ValueError, match="2 image placeholder"):
        conv_preprocess("insight_doc", conversations, {"images": [_png_bytes((1, 2, 3))]})


def test_insight_doc_converter_roundtrip_into_seedomni_transform():
    converter = _load_converter_module()
    img0, img1 = _png_bytes((10, 20, 30)), _png_bytes((40, 50, 60))
    raw_row = {
        "id": "doc_0",
        "data_source": "docvqa_answerable",
        "num_tool_calls": 1,
        "tools": _sample_tools(),
        "images": [{"bytes": img0, "path": None}, {"bytes": img1, "path": None}],
        "messages": [
            {"role": "system", "content": "Research assistant."},
            {"role": "user", "content": "Image 0:<image>\n\nWhat is the JOB NO.?"},
            {
                "role": "assistant",
                "content": (
                    "<think>Check top-left.</think>\nZooming in.\n"
                    '<tool_call>\n{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [38, 136, 507, 285], "img_idx": 0}}\n</tool_call>'
                ),
            },
            {"role": "tool", "content": "Image 1:<image>"},
            {"role": "assistant", "content": "7301275."},
        ],
    }

    converted = converter.convert_row(raw_row)
    assert converted["source_name"] == "insight_doc"
    parsed_convs = json.loads(converted["conversations"].decode("utf-8"))
    assert parsed_convs[0]["tools"] == _sample_tools()
    assert parsed_convs[2]["reasoning_content"] == "Check top-left."
    assert parsed_convs[2]["tool_calls"][0]["id"] == "call_0"
    assert parsed_convs[3]["tool_call_id"] == "call_0"

    # Run through SeedOmni's transform (no processor -> inspects raw ConversationItem list).
    results = process_seedomni_example(converted, processor=None)
    assert len(results) == 1
    items: list[ConversationItem] = results[0]["conversation_list"]

    image_items = [item for item in items if item.type == "image"]
    assert len(image_items) == 2
    assert [item.role for item in image_items] == ["user", "tool"]
    assert image_items[1].meta["tool_call_id"] == "call_0"
    assert tuple(image_items[0].value[:, 0, 0].tolist()) == (10, 20, 30)
    assert tuple(image_items[1].value[:, 0, 0].tolist()) == (40, 50, 60)


def test_seedomni_transform_rejects_non_text_system_item():
    example = {
        "source_name": "insight_doc",
        "conversations": [
            {"role": "system", "content": [{"type": "image"}]},
            {"role": "user", "content": "hi"},
        ],
        "images": [_png_bytes((0, 0, 0))],
    }
    with pytest.raises(ValueError, match="system turns carry text only"):
        process_seedomni_example(example, processor=None)


def test_insight_doc_preserves_literal_image_tag_in_system_string():
    conversations = [
        {"role": "system", "content": "Refer to images using <image> markers."},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    constructed, media_refs = conv_preprocess("insight_doc", conversations, {})
    assert media_refs == {}
    assert constructed[0] == ["system", ("text", "Refer to images using <image> markers.")]


def test_sp_shard_modality_groups_includes_tool_and_excludes_assistant_images():
    u_img = ConversationItem(type="image", value=torch.zeros(2, 3), role="user")
    t_img = ConversationItem(type="image", value=torch.ones(2, 3), role="tool")
    a_img = ConversationItem(type="image", value=torch.full((2, 3), 2.0), role="assistant")
    groups = modality_groups([[u_img, t_img, a_img]])
    assert groups == [[u_img, t_img]]


def test_insight_doc_preserves_shared_options_on_synthetic_system_message():
    conversations = {
        "tools": _sample_tools(),
        "messages": [
            {"role": "user", "content": "hi", "thinking_mode": "chat", "reasoning_effort": "low"},
            {"role": "assistant", "content": "hello"},
        ],
    }
    constructed, media_refs = conv_preprocess("insight_doc", conversations, {})
    assert media_refs == {}
    assert constructed[0][0] == "system"
    sys_meta = constructed[0][1][2]
    assert sys_meta["tools"] == _sample_tools()
    assert sys_meta["thinking_mode"] == "chat"
    assert sys_meta["reasoning_effort"] == "low"


def test_insight_doc_write_shards_rejects_existing_parquet_files(tmp_path: Path):
    converter = _load_converter_module()
    stale = tmp_path / "train-00001.parquet"
    stale.write_bytes(b"stale")
    row = {
        "source_name": "insight_doc",
        "conversations": b"[]",
        "images": [],
        "id": "0",
        "data_source": "docvqa",
        "num_tool_calls": 0,
    }
    with pytest.raises(FileExistsError, match="already contains 1 parquet shard"):
        converter.write_shards([row], tmp_path, rows_per_shard=10)
    stale.unlink()

    nested_dir = tmp_path / "subdir"
    nested_dir.mkdir()
    nested_stale = nested_dir / "train-00002.parquet"
    nested_stale.write_bytes(b"stale")
    with pytest.raises(FileExistsError, match="subdir/train-00002.parquet"):
        converter.write_shards([row], tmp_path, rows_per_shard=10)
    nested_stale.unlink()

    written = converter.write_shards([row], tmp_path, rows_per_shard=10)
    assert [p.name for p in written] == ["train-00000.parquet"]
