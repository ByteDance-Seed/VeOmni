"""CPU preprocessor for the MiniMax-H3-Image VAE module."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

from ....utils.conversation import _OMNI_TOKEN_LEN, ConversationItem
from ...module_processing_base import ModulePreprocessorBase
from ..item_meta import IMAGE_LATENT_KEY, IMAGE_PREPARED_KEY
from .configuration import MiniMaxH3ImageVaeConfig


def _resize_target_image(image: Image.Image, target_height: int, target_width: int) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    if (width, height) == (target_width, target_height):
        return image
    scale = max(target_width / width, target_height / height)
    resized = image.resize((round(width * scale), round(height * scale)), Image.Resampling.BILINEAR)
    left = round((resized.width - target_width) / 2)
    top = round((resized.height - target_height) / 2)
    return resized.crop((left, top, left + target_width, top + target_height))


def _resize_reference_image(image: Image.Image, min_short_edge: int, max_short_edge: int) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    short_edge = min(image.size)
    if short_edge < 32:
        raise ValueError(f"A reference image needs at least 32 pixels on each side, got {image.size}.")
    if min_short_edge <= short_edge <= max_short_edge:
        return image
    scale = (min_short_edge if short_edge < min_short_edge else max_short_edge) / short_edge
    size = tuple(max(32, round(side * scale / 32) * 32) for side in image.size)
    return image if size == image.size else image.resize(size, Image.Resampling.BICUBIC)


def _pil_to_chw_float(image: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1).mul_(1.0 / 255.0).contiguous()


def _to_pil(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if torch.is_tensor(value):
        t = value.detach().cpu()
        if t.ndim == 4:
            t = t[0]
        if t.dtype != torch.uint8:
            t = t.float().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
        return Image.fromarray(t.permute(1, 2, 0).numpy(), mode="RGB")
    raise TypeError(f"Unsupported image value type for MiniMax-H3-Image VAE: {type(value).__name__}.")


class MiniMaxH3ImageVaePreprocessor(ModulePreprocessorBase):
    """Prepare target and reference images on CPU for MiniMax-H3-Image VAE."""

    def __init__(self, config: MiniMaxH3ImageVaeConfig, **kwargs: Any) -> None:
        del kwargs
        self.config = config

    @classmethod
    def from_pretrained(
        cls,
        module_path: str,
        *,
        config_overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> MiniMaxH3ImageVaePreprocessor:
        config = MiniMaxH3ImageVaeConfig.from_pretrained(module_path, model_config=config_overrides)
        return cls(config, **kwargs)

    def _token_count(self, height: int, width: int) -> int:
        h_lat = height // self.config.spatial_compression_ratio
        w_lat = width // self.config.spatial_compression_ratio
        return (h_lat // self.config.patch_size[1]) * (w_lat // self.config.patch_size[2])

    def preprocess_conversations(
        self,
        conversation_list: list[list[ConversationItem]],
        inference: bool = False,
        **kwargs: Any,
    ) -> None:
        del inference, kwargs
        for sample in conversation_list or []:
            for item in sample:
                if item.is_dummy or item.type != "image":
                    continue
                if item.meta.get(IMAGE_LATENT_KEY):
                    continue
                if item.meta.get(IMAGE_PREPARED_KEY) and torch.is_tensor(item.value):
                    h, w = int(item.value.shape[-2]), int(item.value.shape[-1])
                    item.meta[_OMNI_TOKEN_LEN] = self._token_count(h, w)
                    continue

                pil = _to_pil(item.value)
                if item.role == "assistant":
                    pil = _resize_target_image(pil, self.config.height, self.config.width)
                else:
                    pil = _resize_reference_image(pil, self.config.ref_min_short_edge, self.config.ref_max_short_edge)
                tensor = _pil_to_chw_float(pil)
                item.value = tensor
                item.meta[IMAGE_PREPARED_KEY] = True
                item.meta[_OMNI_TOKEN_LEN] = self._token_count(int(tensor.shape[-2]), int(tensor.shape[-1]))
