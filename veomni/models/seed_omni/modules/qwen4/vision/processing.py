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

"""Processors and CPU worker preprocessor for :class:`Qwen4VisionEncoder`."""

from __future__ import annotations

import os
from typing import Any

import torch
from transformers import Qwen2VLImageProcessor
from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

from ......data.seed_omni.utils.media_metadata import VIDEO_METADATA_KEY
from ....utils.conversation import _IMG_TAG_KEY, _OMNI_TOKEN_LEN, ConversationItem, iter_desired_items
from ...module_processing_base import ModulePreprocessorBase
from ..carrier import OMNI_GRID
from .configuration import Qwen4VisionEncoderConfig


Qwen4VisionImageProcessor = Qwen2VLImageProcessor
Qwen4VisionVideoProcessor = Qwen3VLVideoProcessor


def _video_metadata(items: list[ConversationItem]) -> list[dict[str, Any]]:
    declared = []
    for it in items:
        video_metadata = (it.meta or {}).get(VIDEO_METADATA_KEY)
        if video_metadata is None:
            raise ValueError(
                f"qwen4_vision: a video item carries no meta[{VIDEO_METADATA_KEY!r}]. "
                "Video items must carry VideoMetadata from veomni/data/seed_omni/utils/video.load_video."
            )
        declared.append(
            {
                "total_num_frames": video_metadata.total_num_frames,
                "fps": video_metadata.fps,
                "frames_indices": video_metadata.frames_indices,
            }
        )
    return declared


def _store_patches(
    items: list[ConversationItem],
    pixel_values: torch.Tensor,
    grid_thw: torch.Tensor,
    dtype: Any,
    *,
    spatial_merge_size: int = 2,
) -> None:
    grids = grid_thw.tolist()
    sizes = [int(g[0] * g[1] * g[2]) for g in grids]
    chunks = torch.split(pixel_values, sizes, dim=0)
    merge_area = spatial_merge_size**2
    for it, px, g in zip(items, chunks, grids, strict=True):
        it.value = px.to(dtype=dtype)
        it.meta[OMNI_GRID] = g
        it.meta[_OMNI_TOKEN_LEN] = int(g[0] * g[1] * g[2]) // merge_area


class Qwen4VisionPreprocessor(ModulePreprocessorBase):
    """Worker-side image/video patchify + normalize for Qwen4 vision tower."""

    def __init__(
        self,
        image_processor: Any,
        video_processor: Any,
        dtype: torch.dtype | None = None,
        dummy_pixel_values: torch.Tensor | None = None,
        dummy_grid: list[int] | None = None,
        spatial_merge_size: int = 2,
    ) -> None:
        self._image_processor = image_processor
        self._video_processor = video_processor
        self._dtype = dtype
        self._dummy_pixel_values = dummy_pixel_values
        self._dummy_grid = dummy_grid
        self._spatial_merge_size = int(spatial_merge_size)

    @classmethod
    def from_pretrained(cls, module_path: str, **kwargs: Any) -> Qwen4VisionPreprocessor:
        config_overrides = kwargs.get("config_overrides") or {}
        has_img = os.path.isfile(os.path.join(module_path, "preprocessor_config.json")) or os.path.isfile(
            os.path.join(module_path, "processor_config.json")
        )
        image_processor = Qwen4VisionImageProcessor.from_pretrained(module_path) if has_img else None
        has_vid = os.path.isfile(os.path.join(module_path, "video_preprocessor_config.json")) or has_img
        video_processor = Qwen4VisionVideoProcessor.from_pretrained(module_path) if has_vid else None
        if image_processor is not None:
            for key in ("min_pixels", "max_pixels"):
                if key in config_overrides and config_overrides[key] is not None:
                    setattr(image_processor, key, config_overrides[key])
        spatial_merge_size = getattr(image_processor, "merge_size", 2)
        return cls(
            image_processor=image_processor,
            video_processor=video_processor,
            dtype=kwargs.get("dtype") or torch.bfloat16,
            spatial_merge_size=int(spatial_merge_size),
        )

    def bind_dummy_inputs(self, config: Any, dtype: torch.dtype | None = None) -> None:
        """Training-only FSDP-anchor dummy derived from ``config.vision_config``."""
        cfg = getattr(config, "vision_config", config)
        merge = int(getattr(cfg, "spatial_merge_size", self._spatial_merge_size))
        in_channels = int(getattr(cfg, "in_channels", 3))
        temporal_patch_size = int(getattr(cfg, "temporal_patch_size", 2))
        patch_size = int(getattr(cfg, "patch_size", 16))
        t, h, w = 1, 2 * merge, 2 * merge
        pixel_row = in_channels * temporal_patch_size * patch_size * patch_size
        resolved_dtype = dtype or self._dtype or torch.bfloat16
        self._dtype = resolved_dtype
        self._spatial_merge_size = merge
        self._dummy_pixel_values = torch.zeros(t * h * w, pixel_row, dtype=resolved_dtype)
        self._dummy_grid = [t, h, w]

    def set_dummy_inputs(self, dummy_inputs: dict[str, Any] | None) -> None:
        if not dummy_inputs:
            return
        pv = dummy_inputs.get("pixel_values")
        grid = dummy_inputs.get("image_grid_thw")
        if pv is not None and grid is not None:
            self._dummy_pixel_values = pv.detach().cpu()
            self._dummy_grid = grid.detach().cpu().tolist()[0]

    def _make_dummy_image_item(self) -> ConversationItem:
        if self._dummy_pixel_values is not None and self._dummy_grid is not None:
            pv = self._dummy_pixel_values
            grid = list(self._dummy_grid)
        else:
            merge = self._spatial_merge_size
            t, h, w = 1, 2 * merge, 2 * merge
            patch_size = getattr(self._image_processor, "patch_size", 16)
            temporal_patch_size = getattr(self._image_processor, "temporal_patch_size", 2)
            pixel_row = 3 * temporal_patch_size * patch_size * patch_size
            pv = torch.zeros(t * h * w, pixel_row, dtype=self._dtype or torch.bfloat16)
            grid = [t, h, w]
        merge_area = self._spatial_merge_size**2
        return ConversationItem(
            type="image",
            value=pv,
            role="user",
            is_dummy=True,
            meta={
                _IMG_TAG_KEY: "und",
                OMNI_GRID: grid,
                _OMNI_TOKEN_LEN: int(grid[0] * grid[1] * grid[2]) // merge_area,
            },
        )

    def __call__(self, batch: dict[str, Any], inference: bool = False, **kwargs: Any) -> None:
        del kwargs
        conversations = batch.get("conversation_list")
        if not conversations:
            return
        dtype = self._dtype or torch.bfloat16
        image_items = [
            it for it in iter_desired_items(conversations, types=["image"], roles=["user"]) if not it.is_dummy
        ]
        video_items = [
            it for it in iter_desired_items(conversations, types=["video"], roles=["user"]) if not it.is_dummy
        ]
        if image_items:
            processed = self._image_processor(images=[it.value for it in image_items], return_tensors="pt")
            _store_patches(
                image_items,
                processed["pixel_values"],
                processed["image_grid_thw"],
                dtype=dtype,
                spatial_merge_size=self._spatial_merge_size,
            )
        if video_items:
            processed = self._video_processor(
                videos=[it.value for it in video_items],
                video_metadata=_video_metadata(video_items),
                do_sample_frames=False,
                return_tensors="pt",
            )
            _store_patches(
                video_items,
                processed["pixel_values_videos"],
                processed["video_grid_thw"],
                dtype=dtype,
                spatial_merge_size=self._spatial_merge_size,
            )

        if not inference:
            for sample in conversations:
                has_visual = any(
                    not it.is_dummy and it.type in ("image", "video") and it.role == "user" for it in sample
                )
                if not has_visual:
                    sample.append(self._make_dummy_image_item())


__all__ = [
    "Qwen4VisionEncoderConfig",
    "Qwen4VisionImageProcessor",
    "Qwen4VisionPreprocessor",
    "Qwen4VisionVideoProcessor",
]
