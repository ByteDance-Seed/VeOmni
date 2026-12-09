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

"""Per-module image processor + worker-side preprocessor for :class:`LladaVVision`.

Owns all image preprocessing for LLaDA-V: converts ``type == "image"`` items in
``conversation_list`` from raw images (PIL / ndarray / path) into normalized
``[3, H, W]`` pixel tensors and records each image's token span
``side * (side + 1)`` on ``item.meta[_OMNI_TOKEN_LEN]``. Text items are left
completely untouched for ``llada_text_encoder``.
"""

from __future__ import annotations

import os
from typing import Any

import torch
from transformers import AutoImageProcessor, SiglipImageProcessor

from ....utils.conversation import _OMNI_TOKEN_LEN, ConversationItem
from ...module_processing_base import ModulePreprocessorBase
from .configuration import LladaVVisionConfig


_DEFAULT_IMAGE_SIZE = 384
_DEFAULT_PATCH_SIZE = 14


def _image_seq_len_from_config(config: Any) -> int:
    vision_cfg = getattr(config, "vision_config", None)
    if isinstance(vision_cfg, dict):
        image_size = int(vision_cfg.get("image_size", _DEFAULT_IMAGE_SIZE))
        patch_size = int(vision_cfg.get("patch_size", _DEFAULT_PATCH_SIZE))
    else:
        image_size = int(getattr(vision_cfg, "image_size", _DEFAULT_IMAGE_SIZE))
        patch_size = int(getattr(vision_cfg, "patch_size", _DEFAULT_PATCH_SIZE))
    side = image_size // patch_size
    return side * (side + 1)


def _image_size_from_config(config: Any) -> int:
    vision_cfg = getattr(config, "vision_config", None)
    if isinstance(vision_cfg, dict):
        return int(vision_cfg.get("image_size", _DEFAULT_IMAGE_SIZE))
    return int(getattr(vision_cfg, "image_size", _DEFAULT_IMAGE_SIZE))


def _to_pil(value: Any) -> Any:
    """Convert a ``(C, H, W)`` uint8 tensor from ``fetch_images`` to a PIL image."""
    from PIL import Image

    if isinstance(value, torch.Tensor):
        return Image.fromarray(value.permute(1, 2, 0).contiguous().cpu().numpy())
    return value


class LladaVVisionPreprocessor(ModulePreprocessorBase):
    """Worker-side SigLIP image normalization for ``type == "image"`` items."""

    def __init__(
        self,
        image_processor: Any,
        *,
        image_seq_len: int,
    ) -> None:
        self._image_processor = image_processor
        self._image_seq_len = int(image_seq_len)

    @classmethod
    def from_pretrained(
        cls,
        module_path: str,
        *,
        config_overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LladaVVisionPreprocessor:
        """Build from the ``llada_v_vision`` subfolder alone — no model instance needed."""
        del config_overrides, kwargs
        config = LladaVVisionConfig.from_pretrained(module_path)
        if os.path.exists(os.path.join(module_path, "preprocessor_config.json")):
            image_processor = AutoImageProcessor.from_pretrained(module_path)
        else:
            size = _image_size_from_config(config)
            image_processor = SiglipImageProcessor(
                size={"height": size, "width": size},
                image_mean=[0.5] * 3,
                image_std=[0.5] * 3,
            )
        return cls(image_processor, image_seq_len=_image_seq_len_from_config(config))

    def preprocess_conversations(
        self, conversation_list: list[list[ConversationItem]], inference: bool = False, **kwargs: Any
    ) -> None:
        """Normalize ``type == "image"`` items into ``[3, H, W]`` pixel tensors."""
        del inference, kwargs
        for sample in conversation_list or []:
            raw_items: list[ConversationItem] = []
            for item in sample:
                if getattr(item, "type", None) != "image" or getattr(item, "is_dummy", False):
                    continue
                val = getattr(item, "value", None)
                if isinstance(val, torch.Tensor) and val.is_floating_point():
                    # Already normalized float pixel tensor; just ensure token span metadata is present.
                    item.meta[_OMNI_TOKEN_LEN] = self._image_seq_len
                else:
                    raw_items.append(item)
            if not raw_items:
                continue
            images = [_to_pil(it.value) for it in raw_items]
            pixels = self._image_processor(images=images, return_tensors="pt")["pixel_values"]
            for item, px in zip(raw_items, pixels, strict=True):
                item.value = px
                item.meta[_OMNI_TOKEN_LEN] = self._image_seq_len


__all__ = ["LladaVVisionPreprocessor"]
