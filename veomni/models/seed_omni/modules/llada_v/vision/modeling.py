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

"""The LLaDA-V SigLIP tower and projector as a standalone SeedOmni module.

Split out of :mod:`..modeling` so the tower gets its own parallel plan and its own
attention backend. While it lived inside the mask predictor, the vendored model
pinned it to ``sdpa`` because a Ulysses flash kernel would have all-to-all'd the
patch sequence every rank already holds whole -- a real constraint, but one that
also denied the tower flash entirely and tied its FSDP shard to the backbone's
parameter count. As its own node it keeps that pin (SP still replicates patches)
while the backbone is free to choose.

What it emits is the *projected* row set the backbone scatters: ``[num_images *
image_seq_len, hidden]``, with the per-image newline row already appended. The
projector and ``image_newline`` belong here rather than on the backbone because
they run before the rows leave the tower, and keeping them here is what lets the
split be a pure key-prefix slice of the upstream checkpoint.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from transformers.models.siglip.configuration_siglip import SiglipVisionConfig
from transformers.models.siglip.modeling_siglip import SiglipVisionModel

from ....mixins.base_mixin import BaseMixin
from ....mixins.inference_module_mixin import InferenceModuleMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ...module_modeling_base import PretrainedOmniModule
from .configuration import LladaVVisionConfig
from .processing import LladaVVisionPreprocessor


def _as_image_batch(pixels: torch.Tensor) -> torch.Tensor:
    """Normalize a per-item pixel tensor (``[3, H, W]`` or ``[N, 3, H, W]``) to 4-D."""
    if pixels.dim() == 3:
        return pixels.unsqueeze(0)
    if pixels.dim() == 4:
        return pixels
    raise ValueError(f"LladaVVision expected 3-D or 4-D pixel_values, got shape {tuple(pixels.shape)}.")


def _siglip_config(raw: Any) -> SiglipVisionConfig:
    """The tower's own config out of whatever the layout handed over.

    ``build_config`` may pass the upstream ``vision_config`` dict, an already
    built ``SiglipVisionConfig``, or the whole ``LLaDAVConfig``; all three carry
    the fields, and normalising here keeps the caller from having to know which.
    """
    if isinstance(raw, SiglipVisionConfig):
        return raw
    if isinstance(raw, dict):
        return SiglipVisionConfig(**raw)
    inner = getattr(raw, "vision_config", None)
    if inner is None:
        raise ValueError("LladaVVision: no `vision_config` on the config it was built with.")
    return _siglip_config(inner)


class TrainingMixin(TrainingModuleMixin):
    """Graph hooks for the LLaDA-V vision tower."""

    config: Any
    device: torch.device
    dtype: torch.dtype

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._pixel_items: list[tuple[Any, int]] = []

    @pre_forward("forward")
    def forward_pre(self, conversation_list: list[Any] = None, **kwargs: Any) -> dict[str, Any]:
        """Collect ``[num_images, 3, H, W]`` from ``type == "image"`` items in carrier order."""
        del kwargs
        pixel_chunks: list[torch.Tensor] = []
        self._pixel_items = []
        for sample in conversation_list or []:
            for item in sample:
                if getattr(item, "type", None) != "image" or getattr(item, "is_dummy", False):
                    continue
                pixels = getattr(item, "value", None)
                if isinstance(pixels, torch.Tensor) and pixels.numel():
                    batch = _as_image_batch(pixels).to(device=self.device, dtype=self.dtype)
                    pixel_chunks.append(batch)
                    self._pixel_items.append((item, int(batch.shape[0])))
        if pixel_chunks:
            return {"pixel_values": torch.cat(pixel_chunks, dim=0)}
        # No image at all: `forward` builds the zero tile that keeps FSDP
        # collectives in step with ranks that do have one.
        return {}

    @post_forward("forward")
    def forward_post(self, image_embeds: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        """Write each image's projected rows back onto its ``type == "image"`` item."""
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
                item.value = image_embeds[offset : offset + span]
                offset += span
            return {}
        # Image-free micro-batch: keep the dummy tower connected to the backbone's
        # autograd graph so FSDP backward fires symmetrically across ranks.
        return {"_vision_dummy_anchor": image_embeds.sum() * 0.0}


class LladaVVision(TrainingMixin, BaseMixin, InferenceModuleMixin, PretrainedOmniModule):
    """SigLIP encoder + the two-layer projector + the per-image newline row.

    The module's own ``forward`` returns the rows the backbone will scatter, so
    the graph edge carries features rather than pixels. Everything the upstream
    ``LLaDAVModel.get_image_features`` does after the tower (project, square-grid
    reshape, append newline, flatten) happens here; the backbone keeps only the
    ``masked_scatter``.
    """

    config_class = LladaVVisionConfig
    preprocessor_class = LladaVVisionPreprocessor
    base_model_prefix = "llada_v_vision"
    #: Matches `LLaDAVPreTrainedModel`'s vision unit boundary (`SiglipEncoderLayer`
    #: only, excluding `SiglipVisionEmbeddings`), so FSDP shards the tower the same
    #: way whether it runs standalone or inside the monolithic model.
    _no_split_modules = ["SiglipEncoderLayer"]
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flash_attn = False

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        # SigLIP is pinned to SDPA (or eager when explicitly requested) so Ulysses
        # never all-to-alls the replicated patch sequence, and overriding here
        # prevents HF's base hook from preloading `veomni_flash_attention_2` on
        # CPU/NPU hosts (Constraint 25).
        del kwargs
        if attn_implementation == "eager":
            return "eager"
        return "sdpa"

    def __init__(self, config: LladaVVisionConfig):
        super().__init__(config)
        vision_config = _siglip_config(config)
        # Pinned to sdpa (or eager when requested) for the reason the vendored
        # tower gives: under Ulysses a flash-SP kernel would all-to-all the patch
        # sequence every rank holds whole.
        tower_attn = "eager" if self.config._attn_implementation == "eager" else "sdpa"
        self.vision_model = SiglipVisionModel._from_config(vision_config, attn_implementation=tower_attn)
        # `SiglipVisionModel` declares a wider `_no_split_modules` list including
        # `SiglipVisionEmbeddings`; narrow it to `SiglipEncoderLayer` so FSDP unit
        # boundaries stay consistent with `LLaDAVPreTrainedModel`.
        self.vision_model._no_split_modules = ["SiglipEncoderLayer"]
        out_dim = int(getattr(config, "mm_hidden_size", None) or vision_config.hidden_size)
        hidden = int(getattr(config, "hidden_size", None) or out_dim)
        self.mm_projector = nn.Sequential(
            nn.Linear(out_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.image_newline = nn.Parameter(torch.zeros(hidden))
        self.post_init()
        self._freeze_unused_tower_modules()

    def _freeze_unused_tower_modules(self) -> None:
        """Freeze SigLIP submodules that never contribute to ``encode()`` outputs.

        ``encode()`` reads ``outputs.hidden_states[mm_vision_select_layer]``, which
        is captured before ``post_layernorm`` (and before any trailing encoder layers
        when ``mm_vision_select_layer`` selects an earlier layer). Freezing those
        disconnected modules preserves their checkpoint keys while preventing DDP
        unused-parameter errors when the vision module is unfrozen.
        """
        post_ln = getattr(self.vision_model, "post_layernorm", None)
        if post_ln is not None:
            post_ln.requires_grad_(False)
        head = getattr(self.vision_model, "head", None)
        if head is not None:
            head.requires_grad_(False)
        encoder = getattr(self.vision_model, "encoder", None)
        layers = getattr(encoder, "layers", None) if encoder is not None else None
        if layers is not None:
            num_layers = len(layers)
            select_layer = int(self.config.mm_vision_select_layer)
            used_layers = select_layer if select_layer >= 0 else (num_layers + 1 + select_layer)
            if 0 <= used_layers < num_layers:
                for layer in layers[used_layers:]:
                    layer.requires_grad_(False)

    @property
    def image_seq_len(self) -> int:
        """Placeholder rows one image occupies: ``side * (side + 1)``.

        ``side`` is the patch grid the tower emits, and each row of it gains one
        trailing newline row -- which is why the +1 is on the *shorter* factor.
        """
        cfg = _siglip_config(self.config)
        side = cfg.image_size // cfg.patch_size
        return side * (side + 1)

    def _init_weights(self, module):
        """Initialize ``mm_projector`` leaves and zero ``image_newline`` after meta materialisation.

        ``to_empty()`` discards constructor initialization on the meta random-init
        path. ``SiglipVisionModel`` initializes its own parameters via
        ``SiglipPreTrainedModel._init_weights`` during ``smart_apply``; this hook
        covers the projector ``nn.Linear`` layers and ``image_newline`` that belong
        directly to ``LladaVVision``.
        """
        if isinstance(module, nn.Linear):
            std = float(getattr(self.config, "initializer_range", 0.02))
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        newline = getattr(module, "image_newline", None)
        if newline is not None:
            newline.data.zero_()

    def encode(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        """``[num_images, 3, H, W]`` pixels to the backbone's ``[rows, hidden]``.

        Kept separate from ``forward`` so the training hook and the FSM share one
        definition of the geometry; ``forward`` is the graph endpoint and is what
        the executor calls.
        """
        tower_dtype = self.vision_model.embeddings.patch_embedding.weight.dtype
        outputs = self.vision_model(
            pixel_values.to(tower_dtype),
            output_hidden_states=True,
        )
        features = self.mm_projector(outputs.hidden_states[self.config.mm_vision_select_layer])
        num_images, num_patches, width = features.shape
        side = int(num_patches**0.5)
        if side * side != num_patches:
            raise ValueError(f"LladaVVision expects a square patch grid, got {num_patches} patches per image.")
        grid = features.view(num_images, side, side, width)
        newline = self.image_newline.to(grid.dtype).view(1, 1, 1, width).expand(num_images, side, 1, width)
        return {"image_embeds": torch.cat([grid, newline], dim=2).reshape(-1, width)}

    def forward(self, pixel_values: torch.Tensor | None = None, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Graph endpoint: ``pixel_values`` in, ``image_embeds`` out.

        A batch with no image still runs the tower on a zero tile so FSDP
        all-gathers stay matched with ranks that do carry images. The zero tile
        contributes nothing to the loss (multiplied by 0.0 and anchored into the
        backbone's input embeddings when the batch is image-free).
        """
        del kwargs
        if pixel_values is not None:
            return self.encode(pixel_values)
        size = _siglip_config(self.config).image_size
        channels = _siglip_config(self.config).num_channels
        anchor = self.image_newline
        dummy = anchor.new_zeros(1, channels, size, size)
        # Zero-gradient anchor: keeps the tower's collectives in step without
        # letting this branch affect the loss value.
        return {"image_embeds": self.encode(dummy)["image_embeds"].to(anchor.dtype) * 0.0}

    @torch.no_grad()
    def generate(
        self,
        conversation_list: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """FSM ``prompt_encode`` step: project ``type == "image"`` items' pixels into embeddings."""
        del kwargs
        items = conversation_list or []
        samples = items if (items and isinstance(items[0], (list, tuple))) else ([items] if items else [])
        tower_dtype = self.vision_model.embeddings.patch_embedding.weight.dtype
        for sample in samples:
            for item in sample:
                if getattr(item, "type", None) != "image" or getattr(item, "is_dummy", False):
                    continue
                pixels = getattr(item, "value", None)
                if isinstance(pixels, torch.Tensor) and pixels.numel():
                    batch = pixels.unsqueeze(0) if pixels.dim() == 3 else pixels
                    rows = self.forward(pixel_values=batch.to(device=self.device, dtype=tower_dtype))["image_embeds"]
                    item.value = rows
        return {"conversation_list": conversation_list}


__all__ = ["LladaVVision"]
