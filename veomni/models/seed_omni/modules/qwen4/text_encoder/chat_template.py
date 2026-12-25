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

"""Qwen4 ChatML template (text + image + video)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from ......data.seed_omni.utils.media_metadata import VIDEO_METADATA_KEY
from ....utils.conversation import _OMNI_TOKEN_LEN, ConversationItem
from ...text_encoder.chat_template import TextEncoderChatTemplate
from ..vision.processing import _OMNI_GRID


def _frame_timestamps(item: ConversationItem, num_patches: int, temporal_patch_size: int) -> list[float]:
    metadata = (item.meta or {}).get(VIDEO_METADATA_KEY)
    if metadata is not None:
        stamps = metadata.frame_timestamps(int(temporal_patch_size))
        if len(stamps) >= num_patches:
            return stamps[:num_patches]
    patch = max(1, int(temporal_patch_size))
    return [float(patch * i) for i in range(num_patches)]


@dataclass(frozen=True)
class Qwen4ChatMarkers:
    im_start_token: str = "<|im_start|>"
    im_end_token: str = "<|im_end|>"
    assistant_prefix: str = "<|im_start|>assistant\n"
    vision_start_token: str = "<|vision_start|>"
    vision_end_token: str = "<|vision_end|>"


class Qwen4ChatTemplate(TextEncoderChatTemplate):
    """ChatML template matching Qwen4's tokenizer markers and multimodal framing."""

    chat_markers: Qwen4ChatMarkers
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2

    def __init__(self, tokenizer: Any):
        super().__init__(tokenizer)
        self.chat_markers = Qwen4ChatMarkers()
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.im_end_token_id = int(im_end_id) if im_end_id is not None else self.eos_token_id

    def apply_chat_template(self, sample: list[ConversationItem]) -> list[ConversationItem]:
        markers = self.chat_markers
        out: list[ConversationItem] = []
        dummy_parts: list[ConversationItem] = []
        prev_role: str | None = None

        def close_turn(role: str) -> None:
            out.append(
                self._build_conversation_item(
                    "text", markers.im_end_token + "\n", role, loss_mask=int(role == "assistant")
                )
            )

        for item in sample:
            role = item.role
            if item.is_dummy:
                dummy_parts.append(item)
                continue

            if role != prev_role:
                if prev_role is not None:
                    close_turn(prev_role)
                out.append(
                    self._build_conversation_item("text", markers.im_start_token + role + "\n", role, loss_mask=0)
                )
                prev_role = role

            if item.type == "text":
                out.append(self._build_conversation_item("text", str(item.value), role))
            elif item.type == "video":
                out.extend(self._video_segments(item, role))
            elif item.type == "image":
                out.append(self._build_conversation_item("text", markers.vision_start_token, role, loss_mask=0))
                out.append(item)
                out.append(self._build_conversation_item("text", markers.vision_end_token, role, loss_mask=0))
            else:
                raise ValueError(f"Qwen4 text encoder only supports text/image/video items, got {item.type!r}")

        if prev_role is not None:
            close_turn(prev_role)
        out.extend(dummy_parts)
        return out

    def _video_segments(self, item: ConversationItem, role: str) -> list[ConversationItem]:
        markers = self.chat_markers
        grid = (item.meta or {}).get(_OMNI_GRID) or (item.meta or {}).get("grid_thw")
        value = item.value
        num_frames = None
        h = w = 0
        if isinstance(value, torch.Tensor) and value.dim() == 2 and grid is not None:
            t, h, w = (int(x) for x in torch.as_tensor(grid).reshape(-1).tolist())
            patch_rows_per_frame = h * w
            if patch_rows_per_frame > 0 and value.size(0) == t * patch_rows_per_frame:
                num_frames = t
        if num_frames is None:
            return [
                self._build_conversation_item("text", markers.vision_start_token, role, loss_mask=0),
                item,
                self._build_conversation_item("text", markers.vision_end_token, role, loss_mask=0),
            ]

        timestamps = _frame_timestamps(item, num_frames, self.temporal_patch_size)
        per_frame = value.size(0) // num_frames
        meta = dict(item.meta or {})
        meta[_OMNI_GRID] = [1, h, w]
        if _OMNI_TOKEN_LEN in meta:
            meta[_OMNI_TOKEN_LEN] = int(meta[_OMNI_TOKEN_LEN]) // num_frames
        out: list[ConversationItem] = []
        for frame in range(num_frames):
            out.append(self._build_conversation_item("text", f"<{timestamps[frame]:.1f} seconds>", role, loss_mask=0))
            out.append(self._build_conversation_item("text", markers.vision_start_token, role, loss_mask=0))
            out.append(
                ConversationItem(
                    type=item.type,
                    value=value[frame * per_frame : (frame + 1) * per_frame],
                    role=item.role,
                    meta=dict(meta),
                )
            )
            out.append(self._build_conversation_item("text", markers.vision_end_token, role, loss_mask=0))
        return out

    def apply_generation_prompt(
        self,
        sample: list[ConversationItem],
        *,
        generation_kwargs: dict[str, Any] | None = None,
    ) -> list[ConversationItem]:
        del generation_kwargs
        out = list(sample)
        out.append(self._build_conversation_item("text", self.chat_markers.assistant_prefix, "assistant", loss_mask=0))
        return out
