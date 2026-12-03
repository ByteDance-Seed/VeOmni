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

"""LLaDA-V text encoder (wte + lm_head + multimodal denoising FSM)."""

from __future__ import annotations

from typing import Any

import torch

from ...llada.text_encoder.modeling import SIGNAL_TEXT_DONE, LladaTextEncoder
from .configuration import LladaVTextEncoderConfig
from .processing import LladaVTextEncoderPreprocessor


class LladaVTextEncoder(LladaTextEncoder):
    """LLaDA-V vocabulary module + multimodal low-confidence remasking FSM.

    Inherits ``encode`` and ``decode`` verbatim from :class:`LladaTextEncoder`.
    In generation, captures ``image_embeds`` (written upstream by
    ``llada_v_vision`` in ``prompt_encode``) and ``image_mask`` on step 0, and
    emits them alongside ``inputs_embeds`` on every denoising pass so
    ``llada_v_llm`` scatters the image features into every re-encoded row.
    """

    config_class = LladaVTextEncoderConfig
    preprocessor_class = LladaVTextEncoderPreprocessor
    base_model_prefix = "llada_v_text_encoder"

    def __init__(self, config: LladaVTextEncoderConfig):
        super().__init__(config)
        self._infer_image_embeds: torch.Tensor | None = None
        self._infer_image_mask: torch.Tensor | None = None

    def reset_local_inference_state(self) -> None:
        super().reset_local_inference_state()
        self._infer_image_embeds = None
        self._infer_image_mask = None

    def _prompt_ids(self, conversation_list: Any) -> torch.Tensor:
        items = conversation_list or []
        if items and not isinstance(items[0], (list, tuple)):
            items = [items]
        for sample in items:
            for item in sample:
                value = getattr(item, "value", None)
                if isinstance(value, dict) and "input_ids" in value:
                    image_embeds = value.get("image_embeds")
                    image_mask = value.get("image_mask")
                    self._infer_image_embeds = (
                        image_embeds.to(self.device) if isinstance(image_embeds, torch.Tensor) else None
                    )
                    self._infer_image_mask = (
                        image_mask.to(self.device) if isinstance(image_mask, torch.Tensor) else None
                    )
                    return value["input_ids"].to(device=self.device, dtype=torch.long).reshape(-1)
        raise ValueError(
            "LladaVTextEncoder.generate: no tokenized prompt in the carrier. The module's preprocessor must run "
            "before the FSM; check that `data_type: seedomni` and `processing.py` are both wired."
        )

    def _embed_current_row(self) -> dict[str, Any]:
        out = super()._embed_current_row()
        if self._infer_image_embeds is not None:
            out["image_embeds"] = self._infer_image_embeds
            image_mask = self._infer_image_mask
            row_len = int(self._diff_x.numel())
            if image_mask is not None:
                flat = image_mask.reshape(-1)
                if int(flat.numel()) < row_len:
                    pad = torch.zeros(row_len - int(flat.numel()), dtype=flat.dtype, device=flat.device)
                    flat = torch.cat([flat, pad])
                elif int(flat.numel()) > row_len:
                    flat = flat[:row_len]
                out["image_mask"] = flat.unsqueeze(0)
            else:
                out["image_mask"] = None
        else:
            out["image_embeds"] = None
            out["image_mask"] = None
        return out


__all__ = ["LladaVTextEncoder", "SIGNAL_TEXT_DONE"]
