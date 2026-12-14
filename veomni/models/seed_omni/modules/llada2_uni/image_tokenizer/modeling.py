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

"""LLaDA2.0-Uni discrete image tokenizer (GlmImage SigLIP-ViT + VQ codec).

Maps an image to **discrete VQ token ids** in the unified LLaDA2.0-Uni
vocabulary (codes ``[0, 16383]`` offset by ``image_token_offset`` = 157184 →
``[157184, 173567]``). The sibling ``text_encoder`` wraps each image's VQ ids
with ``<|image|><|reserved_token_h|><|reserved_token_w|><boi>[VQ…]<|/image|>``
and embeds them with the shared word-embedding table.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch
from transformers.models.glm_image.modeling_glm_image import GlmImageVisionModel, GlmImageVQVAE

from ....mixins.base_mixin import BaseMixin
from ....mixins.metric_meter_mixin import MetricMeterMixin
from ....mixins.offline_encoding_mixin import OfflineEncodingMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem, iter_desired_items
from ...module_modeling_base import PretrainedOmniModule
from .configuration import LladaUniImageTokenizerConfig
from .processing import (
    _OMNI_GRID,
    _OMNI_PIXELS,
    _OMNI_VQ_GRID,
    _OMNI_VQ_IDS,
    LladaUniImageProcessor,
    LladaUniImageTokenizerPreprocessor,
    patchify_llada2_uni_images,
)


def extract_image_tokenizer_inputs(
    conversation_list: list[list[ConversationItem]] | None,
    *,
    image_processor: LladaUniImageProcessor | None,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None, list[ConversationItem], list[list[int]]]:
    """Collect patchified pixels, ``image_grid_thw``, items, and host-side grid tuples."""
    items = [
        it
        for it in iter_desired_items(conversation_list, types=["image"])
        if not it.is_dummy and it.value is not None and it.meta.get(_OMNI_VQ_IDS) is None
    ]
    if not items:
        return None, None, [], []

    raw_indices = [idx for idx, it in enumerate(items) if not it.meta.get(_OMNI_PIXELS)]
    raw_patches: list[torch.Tensor] = []
    raw_grids: list[list[int]] = []
    if raw_indices:
        if image_processor is None:
            raise RuntimeError(
                "LladaUniImageTokenizer: samples carry raw images but no image processor is loaded. "
                "Bind `module._image_processor` before forward/generate."
            )
        raw_patches, raw_grids = patchify_llada2_uni_images(
            [items[idx].value for idx in raw_indices],
            image_processor,
            dtype=dtype,
        )

    patches_list: list[torch.Tensor] = []
    grids_list: list[list[int]] = []
    raw_pos = 0
    for it in items:
        if it.meta.get(_OMNI_PIXELS):
            patches_list.append(it.value)
            grids_list.append([int(v) for v in it.meta[_OMNI_GRID]])
        else:
            patches_list.append(raw_patches[raw_pos])
            grids_list.append([int(v) for v in raw_grids[raw_pos]])
            raw_pos += 1

    pixel_values = torch.cat(patches_list, dim=0).to(device=device, dtype=dtype, non_blocking=True)
    image_grid_thw = torch.tensor(grids_list, dtype=torch.long).to(device=device, non_blocking=True)
    return pixel_values, image_grid_thw, items, grids_list


def scatter_image_tokenizer_vq_ids(
    items: list[ConversationItem],
    vq_token_ids: list[torch.Tensor],
    image_grid_thw: torch.Tensor | list[list[int]],
) -> None:
    """Attach encoded VQ token ids and ``(h, w)`` grids onto image items' ``meta``."""
    host_grids = image_grid_thw.tolist() if isinstance(image_grid_thw, torch.Tensor) else image_grid_thw
    for idx, (item, ids) in enumerate(zip(items, vq_token_ids, strict=True)):
        _, h, w = (int(v) for v in host_grids[idx])
        item.meta[_OMNI_VQ_IDS] = ids.to(dtype=torch.long)
        item.meta[_OMNI_VQ_GRID] = (h, w)


class InferenceMixin:
    """FSM ``generate`` — encodes user/source images into discrete VQ token ids."""

    def generate(
        self,
        conversation_list: list[ConversationItem] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        if conversation_list is None:
            return {"conversation_list": conversation_list}
        pixel_values, image_grid_thw, items, host_grids = extract_image_tokenizer_inputs(
            [conversation_list],
            image_processor=self._image_processor,
            device=self.device,
            dtype=self.dtype,
        )
        if pixel_values is None:
            return {"conversation_list": conversation_list}
        outputs = self.encode(
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            image_grid_thw_list=host_grids,
        )
        scatter_image_tokenizer_vq_ids(items, outputs["vq_token_ids"], host_grids)
        return {"conversation_list": conversation_list}


class LladaUniImageTokenizerOfflineMixin(OfflineEncodingMixin):
    """Offline-cache support for ``LladaUniImageTokenizer``."""

    def offline_encode(
        self,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self.encode(pixel_values=pixel_values, image_grid_thw=image_grid_thw, **kwargs)

    def online_process(self, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        return {}

    @pre_forward("online_process")
    def online_process_pre(
        self,
        conversation_list: list[list[ConversationItem]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        self._conversation_carrier = conversation_list
        return {}

    @post_forward("online_process")
    def online_process_post(self, **outputs: Any) -> dict[str, Any]:
        del outputs
        conversation = self._conversation_carrier
        self._conversation_carrier = None
        return {"conversation_list": conversation}


class TrainingMixin(TrainingModuleMixin):
    """Training-graph hooks for :class:`LladaUniImageTokenizer`."""

    config: LladaUniImageTokenizerConfig
    device: torch.device
    dtype: torch.dtype
    _image_processor: LladaUniImageProcessor | None

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Any = None
        self._encode_items: list[ConversationItem] = []
        self._encode_host_grids: list[list[int]] = []

    @pre_forward("encode", "offline_encode")
    def encode_pre(
        self,
        conversation_list: list[list[ConversationItem]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        self._conversation_carrier = conversation_list
        pixel_values, image_grid_thw, items, host_grids = extract_image_tokenizer_inputs(
            conversation_list,
            image_processor=self._image_processor,
            device=self.device,
            dtype=self.dtype,
        )
        self._encode_items = items
        self._encode_host_grids = host_grids
        seqlens = [int(t) * int(h) * int(w) for t, h, w in host_grids]
        self.metric_meter_set_seqlens("encode", seqlens)
        self.metric_meter_set_seqlens("offline_encode", seqlens)
        return {
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "image_grid_thw_list": host_grids,
        }

    @post_forward("encode")
    def encode_post(self, **outputs: Any) -> dict[str, Any]:
        conversation = self._conversation_carrier
        items = self._encode_items
        host_grids = self._encode_host_grids
        self._conversation_carrier = None
        self._encode_items = []
        self._encode_host_grids = []
        if outputs.get("is_dummy", False):
            return {"conversation_list": conversation}
        vq_token_ids: list[torch.Tensor] = outputs.get("vq_token_ids") or []
        grid_thw = host_grids if host_grids else outputs.get("image_grid_thw")
        scatter_image_tokenizer_vq_ids(items, vq_token_ids, grid_thw)
        return {"conversation_list": conversation}

    @post_forward("offline_encode")
    def offline_encode_post(self, **outputs: Any) -> dict[str, Any]:
        out = self.encode_post(**outputs)
        for sample in out["conversation_list"] or []:
            for item in sample:
                if item.type == "image" and item.meta.get("llada2_uni_vq_ids") is not None:
                    item.value = item.meta["llada2_uni_vq_ids"].detach().cpu()
        return out


class MeterMixin(MetricMeterMixin):
    """Per-module training meter for the frozen GlmImage VQ tokenizer."""

    config: LladaUniImageTokenizerConfig

    def estimate_flops(self, seqlens: list[int]) -> float:
        del seqlens
        return 0.0


class LladaUniImageTokenizer(
    LladaUniImageTokenizerOfflineMixin,
    TrainingMixin,
    BaseMixin,
    MeterMixin,
    InferenceMixin,
    PretrainedOmniModule,
):
    """GlmImage vision + VQ codec → discrete image token ids (unified vocab)."""

    config_class = LladaUniImageTokenizerConfig
    image_processor_class = LladaUniImageProcessor
    preprocessor_class = LladaUniImageTokenizerPreprocessor
    base_model_prefix = "llada2_uni_image_tokenizer"
    main_input_name = "pixel_values"
    _no_split_modules = ["GlmImageVisionBlock"]
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_attention_backend = True

    def __init__(self, config: LladaUniImageTokenizerConfig):
        super().__init__(config)
        self.config = config
        # Pin the frozen GlmImage vision tower to sdpa so it cannot inherit a text-side
        # flash attention kernel name from the global ops config.
        self.visual = GlmImageVisionModel._from_config(config.vision_config, attn_implementation="sdpa")
        self.vqmodel = GlmImageVQVAE._from_config(config.vq_config)
        self.image_token_offset = int(config.image_token_offset)
        self.freeze = bool(getattr(config, "freeze", True))
        self._image_processor: LladaUniImageProcessor | None = None
        self.post_init()
        if self.freeze:
            self.requires_grad_(False)

    def freeze_model(self) -> None:
        if self.freeze:
            self.eval()
            self.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.visual.eval()
            self.vqmodel.eval()
        return self

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None) -> None:
        if self.freeze:
            return
        self.visual.gradient_checkpointing_enable(gradient_checkpointing_kwargs)

    def gradient_checkpointing_disable(self) -> None:
        if self.freeze:
            return
        self.visual.gradient_checkpointing_disable()

    def dummy_inputs(self) -> dict[str, Any]:
        """Minimal 2x2-patch dummy image so an image-less rank still runs the vision tower under FSDP2."""
        vc = self.config.vision_config
        patch_dim = vc.in_channels * (vc.patch_size**2)
        grid = torch.tensor([[1, 2, 2]], dtype=torch.long).to(device=self.device, non_blocking=True)
        pixel_values = torch.zeros(4, patch_dim, device=self.device, dtype=self.dtype)
        return {"pixel_values": pixel_values, "image_grid_thw": grid, "image_grid_thw_list": [[1, 2, 2]]}

    def encode(
        self,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        image_grid_thw_list: list[list[int]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        is_dummy = pixel_values is None
        if is_dummy:
            dummy = self.dummy_inputs()
            pixel_values = dummy["pixel_values"]
            image_grid_thw = dummy["image_grid_thw"]
            image_grid_thw_list = dummy["image_grid_thw_list"]

        host_grids = image_grid_thw_list if image_grid_thw_list is not None else image_grid_thw.tolist()
        split_sizes = [int(t) * int(h) * int(w) for t, h, w in host_grids]

        ctx = torch.no_grad() if self.freeze else nullcontext()
        with ctx:
            pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)
            image_grid_thw = image_grid_thw.to(self.device)
            vision_out = self.visual(pixel_values, grid_thw=image_grid_thw)
            hidden = vision_out.last_hidden_state
            hidden_size = hidden.shape[-1]

            hidden_chunks = torch.split(hidden, split_sizes, dim=0)

            vq_token_ids: list[torch.Tensor] = []
            for i, hs in enumerate(hidden_chunks):
                grid_t, grid_h, grid_w = (int(v) for v in host_grids[i])
                hs = hs.view(grid_t, grid_h, grid_w, hidden_size).permute(0, 3, 1, 2).contiguous()
                indices = self.vqmodel.encode(hs).image_tokens.reshape(-1)
                vq_token_ids.append(indices.to(torch.long) + self.image_token_offset)

        if is_dummy:
            return {"vq_token_ids": [], "image_grid_thw": None, "is_dummy": True}
        return {"vq_token_ids": vq_token_ids, "image_grid_thw": image_grid_thw, "is_dummy": False}

    def forward(self, **kwargs) -> dict[str, Any]:  # type: ignore[override]
        return self.encode(**kwargs)


__all__ = [
    "InferenceMixin",
    "LladaUniImageTokenizer",
    "extract_image_tokenizer_inputs",
    "scatter_image_tokenizer_vq_ids",
]
