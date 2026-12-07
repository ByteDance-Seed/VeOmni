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

"""Qwen2.5-VL video SFT must space temporal RoPE by the effective sampling rate."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


TOY_CONFIG = Path(__file__).resolve().parents[2] / "toy_config" / "qwen25vl_toy" / "config.json"


@pytest.fixture
def qwen2_5_vl_processor():
    """Real Qwen2.5-VL processor with a local tokenizer; no checkpoint download required."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import (
        PreTrainedTokenizerFast,
        Qwen2_5_VLProcessor,
        Qwen2VLImageProcessor,
        Qwen2VLVideoProcessor,
    )

    special = ["<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>", "<|im_start|>", "<|im_end|>"]
    vocab = {token: i for i, token in enumerate(["<unk>", "<pad>", *special])}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        unk_token="<unk>",
        pad_token="<pad>",
        additional_special_tokens=special,
    )
    return Qwen2_5_VLProcessor(
        tokenizer=tokenizer,
        image_processor=Qwen2VLImageProcessor(size={"shortest_edge": 56**2, "longest_edge": 56**2}),
        video_processor=Qwen2VLVideoProcessor(size={"shortest_edge": 56**2, "longest_edge": 56**2}),
    )


@pytest.mark.parametrize("duration, expected_second_per_grid", [(6.0, 1.0), (12.0, 1.5), (30.0, 3.75)])
def test_qwen2_5_vl_video_positions_use_effective_fps(qwen2_5_vl_processor, duration, expected_second_per_grid):
    from transformers import Qwen2_5_VLConfig

    from veomni.data import build_chat_template
    from veomni.data.data_transform import process_sample_qwen_vl
    from veomni.models.transformers.qwen2_5vl.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

    config = Qwen2_5_VLConfig(**json.loads(TOY_CONFIG.read_text()))
    position_id_func = Qwen2_5_VLForConditionalGeneration.get_position_id_func(SimpleNamespace(config=config))
    seen = {}

    def recording_position_id_func(**kwargs):
        seen["second_per_grid_ts"] = kwargs.get("second_per_grid_ts")
        return position_id_func(**kwargs)

    sample = {
        "videos": [{"video": np.zeros((int(duration * 30), 56, 56, 3), dtype=np.uint8), "video_fps": 30.0}],
        "conversations": [{"from": "human", "value": "<image>\nquestion"}, {"from": "gpt", "value": "answer"}],
    }
    result = process_sample_qwen_vl(
        sample,
        processor=qwen2_5_vl_processor,
        chat_template=build_chat_template("qwen2_5vl", qwen2_5_vl_processor),
        position_id_func=recording_position_id_func,
        source_name="LLaVA-Video-178K",
        fps=2.0,
        max_frames=16,
        frame_factor=2,
        scale_factor=28,
        video_min_pixels=56**2,
        video_max_pixels=56**2,
    )[0]

    # Same value Qwen2_5_VLProcessor derives: temporal_patch_size / VideoMetadata.sampled_fps.
    assert seen["second_per_grid_ts"].tolist() == pytest.approx([expected_second_per_grid])

    t, h, w = result["video_grid_thw"][0].tolist()
    tokens_per_frame = h * w // config.vision_config.spatial_merge_size**2
    temporal = result["position_ids"][0, result["video_mask"]]
    start = temporal[0]
    tokens_per_second = config.vision_config.tokens_per_second
    expected = (torch.arange(t) * tokens_per_second * expected_second_per_grid).long() + start
    torch.testing.assert_close(temporal[::tokens_per_frame], expected)
