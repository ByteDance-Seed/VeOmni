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

"""Training hooks for :class:`LladaVOmni`.

The objective and the batching are the dense module's -- pack the micro-batch into
one row, count the step's samples from ``on_micro_batches_ready``, divide by their
global total, declare ``loss_is_step_mean``. This module adds only the image
inputs, which need two things the dense path does not:

* **The image rows are concatenated, not stacked.** ``image_embeds`` is
  ``[rows, hidden]`` for the whole micro-batch, and ``rows`` differs per sample.
  Concatenating keeps one leading axis and matches what ``masked_scatter`` wants.
  The rows themselves come from ``llada_v_vision``, which ran as its own node.
* **A batch with no image sends no image keys at all.** ``llada_v_vision`` runs
  its tower on a zero tile and passes ``_vision_dummy_anchor`` into this hook,
  which forwards it as ``vision_dummy_anchor`` so FSDP forward and backward
  collectives stay matched across ranks whose samples differ in whether they
  carry an image.
"""

from __future__ import annotations

from typing import Any

import torch

from ....mixins.base_mixin import BaseMixin
from ....mixins.inference_module_mixin import InferenceModuleMixin
from ...llada.accelerated.accelerated import TrainingMixin as LladaTrainingMixin
from ..modeling import LladaVOmni


class TrainingMixin(LladaTrainingMixin):
    """Dense LLaDA's hooks plus the image inputs."""

    def batch_pre(self, conversation_list: list[Any] = None, **kwargs: Any) -> dict[str, Any]:
        """Pack the text row exactly as the dense module does, then attach the images.

        The text half is delegated rather than copied: packing, the mask-token
        placement and the varlen kwargs all have to match the dense path, and a
        second copy is how those two would drift apart.
        """
        batch = super().batch_pre(conversation_list=conversation_list, **kwargs)
        if not batch:
            return batch

        embed_chunks: list[torch.Tensor] = []
        mask_chunks: list[torch.Tensor] = []
        device = batch["input_ids"].device
        for sample in conversation_list:
            for item in sample:
                value = getattr(item, "value", None)
                if not isinstance(value, dict) or "input_ids" not in value:
                    continue
                embs = value.get("image_embeds")
                if embs is not None:
                    embed_chunks.append(embs.to(device=device))
                mask = value.get("image_mask")
                if mask is not None:
                    mask_chunks.append(mask.to(device=device, dtype=torch.bool))
                else:
                    # An image-free sample still occupies its span of the packed row.
                    # Filling that span with zeros keeps the mask aligned with the
                    # text; leaving it out would shift every later sample's slots.
                    span = int(value["input_ids"].numel())
                    mask_chunks.append(torch.zeros(span, dtype=torch.bool, device=device))
                break

        if embed_chunks:
            # `[rows_i, hidden]` each -> one `[sum(rows_i), hidden]` batch. The rows
            # were produced by `llada_v_vision` and written back onto the carrier, so
            # they follow the same concatenation order as the text row.
            batch["image_embeds"] = torch.cat(embed_chunks, dim=0)
            # Slots follow that same order, so the packed mask is the per-sample
            # masks laid end to end. Emitted only together with `image_embeds`:
            # an image-free batch omits both keys and forwards `vision_dummy_anchor`
            # from `llada_v_vision` instead.
            batch["image_mask"] = torch.cat(mask_chunks, dim=0).unsqueeze(0)
            if batch["image_mask"].shape != batch["input_ids"].shape:
                raise ValueError(
                    "LladaVOmni: the packed `image_mask` does not cover the packed row "
                    f"({tuple(batch['image_mask'].shape)} vs {tuple(batch['input_ids'].shape)}). "
                    "Every sample must emit an `image_mask`, including the image-free ones."
                )
        elif kwargs.get("_vision_dummy_anchor") is not None:
            batch["vision_dummy_anchor"] = kwargs["_vision_dummy_anchor"].to(device=device)
        return batch


class VeOmniMixin(BaseMixin, TrainingMixin, InferenceModuleMixin):
    pass


class LladaVOmniAccelerated(VeOmniMixin, LladaVOmni):
    pass


__all__ = ["LladaVOmniAccelerated"]
