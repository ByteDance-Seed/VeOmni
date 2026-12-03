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

"""Training hooks for :class:`LladaVVision`.

The node's job in the graph is to turn each sample's pixels into the projected
rows its backbone will scatter, and to leave them on the carrier for the next
node. That is one hook: read ``pixel_values`` off the items, run the tower once
over the whole micro-batch, write ``image_embeds`` back onto the items that had
an image.

A micro-batch where **no** sample carries an image still runs the tower, on the
zero tile ``LladaVVision.forward`` builds, and passes a zero scalar anchor
``_vision_dummy_anchor`` forward to ``llada_v_omni``. That keeps both FSDP
forward all-gathers and backward reduce-scatters matched with ranks that do
carry an image.
"""

from __future__ import annotations

from typing import Any

import torch

from .....mixins.base_mixin import BaseMixin
from .....mixins.inference_module_mixin import InferenceModuleMixin
from .....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ..modeling import LladaVVision


class TrainingMixin(TrainingModuleMixin):
    """Graph hooks for the LLaDA-V vision tower."""

    #: This node hands projected rows to `llada_v_omni`; it emits no `_loss`.
    emits_loss: bool = False

    config: Any
    device: torch.device
    dtype: torch.dtype

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._pixel_items: list[tuple[Any, int]] = []

    @pre_forward("forward")
    def forward_pre(self, conversation_list: list[Any] = None, **kwargs: Any) -> dict[str, Any]:
        """``[num_images, 3, H, W]`` for the whole micro-batch, in carrier order."""
        del kwargs
        pixel_chunks: list[torch.Tensor] = []
        self._pixel_items = []
        for sample in conversation_list or []:
            for item in sample:
                value = getattr(item, "value", None)
                if not isinstance(value, dict) or "input_ids" not in value:
                    continue
                pixels = value.get("pixel_values")
                if isinstance(pixels, torch.Tensor) and pixels.numel():
                    # Cast here so float32 preprocessor pixels quantise to the tower
                    # dtype at the same boundary as the single-module path.
                    pixel_chunks.append(pixels.to(device=self.device, dtype=self.dtype))
                    self._pixel_items.append((item, int(pixels.shape[0])))
                break
        if pixel_chunks:
            return {"pixel_values": torch.cat(pixel_chunks, dim=0)}
        # No image at all: `forward` builds the zero tile that keeps FSDP
        # collectives in step with ranks that do have one.
        return {}

    @post_forward("forward")
    def forward_post(self, image_embeds: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        """Write the projected rows back onto each item that supplied an image."""
        del kwargs
        items = self._pixel_items
        self._pixel_items = []
        if items:
            per_image = self.image_seq_len
            total_images = sum(count for _, count in items)
            expected = total_images * per_image
            if int(image_embeds.shape[0]) != expected:
                raise ValueError(
                    f"LladaVVision produced {int(image_embeds.shape[0])} rows for {total_images} images; "
                    f"each image takes `image_seq_len` = {per_image}."
                )
            offset = 0
            for item, count in items:
                span = count * per_image
                rows = image_embeds[offset : offset + span]
                item.value = {**item.value, "image_embeds": rows}
                offset += span
            return {}
        # Image-free micro-batch: keep the dummy tower connected to the backbone's
        # autograd graph so FSDP backward fires symmetrically across ranks.
        return {"_vision_dummy_anchor": image_embeds.sum() * 0.0}


class VeOmniMixin(BaseMixin, TrainingMixin, InferenceModuleMixin):
    pass


class LladaVVisionAccelerated(VeOmniMixin, LladaVVision):
    pass


__all__ = ["LladaVVisionAccelerated"]
