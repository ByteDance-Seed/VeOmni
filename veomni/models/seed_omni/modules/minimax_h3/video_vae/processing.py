"""CPU preprocessor for the MiniMax-H3 Video VAE module."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image

from veomni.data.seed_omni.utils.media_metadata import VIDEO_METADATA_KEY

from ....utils.conversation import _OMNI_TOKEN_LEN, ConversationItem
from ...module_processing_base import ModulePreprocessorBase
from ..item_meta import (
    COND_KIND_KEY,
    IMAGE_PREPARED_KEY,
    KEYFRAME_INDICES_KEY,
    KEYFRAMES_EXTRACTED_KEY,
    NUM_FRAMES_KEY,
    REF_INDEX_KEY,
    VIDEO_LATENT_KEY,
    VIDEO_PREPARED_KEY,
)
from ..text_encoder.processing import resize_and_center_crop_pil, sample_and_resize_video_frames
from .configuration import MiniMaxH3VideoVaeConfig


_TIME_DIVISION_FACTOR = 17
_TIME_DIVISION_REMAINDER = 5


def _video_latent_frames(num_frames: int) -> int:
    # Causal MiniMax-H3 Video VAE groups 17 frames into 5 latent frames with 5-frame remainder.
    # For N = 17k + 5 (e.g. 5 -> 2, 22 -> 7, 39 -> 12, 73 -> 22, 124 -> 37).
    return (num_frames - 5) // 17 * 5 + 2


def _image_to_float_tensor(value: Any, *, height: int | None = None, width: int | None = None) -> torch.Tensor:
    if isinstance(value, Image.Image):
        img = value.convert("RGB")
        if height is not None and width is not None and img.size != (width, height):
            img = resize_and_center_crop_pil(img, height, width)
        return torch.from_numpy(np.array(img, dtype=np.float32)).permute(2, 0, 1).mul_(1.0 / 255.0).contiguous()
    if torch.is_tensor(value):
        t = value.detach().cpu()
        if t.ndim == 4:
            t = t[0]
        if t.dtype == torch.uint8:
            img = Image.fromarray(t.permute(1, 2, 0).numpy(), mode="RGB")
            if height is not None and width is not None and img.size != (width, height):
                img = resize_and_center_crop_pil(img, height, width)
            return torch.from_numpy(np.array(img, dtype=np.float32)).permute(2, 0, 1).mul_(1.0 / 255.0).contiguous()
        return t.float().contiguous()
    raise TypeError(f"Unsupported image value type for MiniMax-H3 Video VAE: {type(value).__name__}.")


class MiniMaxH3VideoVaePreprocessor(ModulePreprocessorBase):
    """Prepare target videos, reference videos, and AV keyframe/reference images on CPU."""

    def __init__(self, config: MiniMaxH3VideoVaeConfig, **kwargs: Any) -> None:
        del kwargs
        self.config = config

    @classmethod
    def from_pretrained(
        cls,
        module_path: str,
        *,
        config_overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> MiniMaxH3VideoVaePreprocessor:
        config = MiniMaxH3VideoVaeConfig.from_pretrained(module_path, model_config=config_overrides)
        return cls(config, **kwargs)

    def _video_token_count(self, num_frames: int, height: int, width: int) -> int:
        t_lat = _video_latent_frames(num_frames)
        h_lat = height // self.config.spatial_compression_ratio
        w_lat = width // self.config.spatial_compression_ratio
        return t_lat * (h_lat // self.config.patch_size[1]) * (w_lat // self.config.patch_size[2])

    def _image_token_count(self, height: int, width: int) -> int:
        h_lat = height // self.config.spatial_compression_ratio
        w_lat = width // self.config.spatial_compression_ratio
        return (h_lat // self.config.patch_size[1]) * (w_lat // self.config.patch_size[2])

    def preprocess_conversations(
        self,
        conversation_list: list[list[ConversationItem]],
        inference: bool = False,
        **kwargs: Any,
    ) -> None:
        del kwargs
        for sample in conversation_list or []:
            has_user_keyframes = any(
                item.role == "user"
                and item.type == "image"
                and not item.is_dummy
                and item.meta.get(COND_KIND_KEY, "keyframe") == "keyframe"
                for item in sample
            )
            extracted_keyframes: list[ConversationItem] = []

            for item in sample:
                if item.is_dummy:
                    continue
                if item.type == "video":
                    if item.meta.get(VIDEO_LATENT_KEY):
                        continue
                    if item.meta.get(VIDEO_PREPARED_KEY) and torch.is_tensor(item.value):
                        video_tensor = item.value
                        num_frames = int(video_tensor.shape[1])
                        height, width = int(video_tensor.shape[2]), int(video_tensor.shape[3])
                    else:
                        pil_frames = sample_and_resize_video_frames(
                            item.value,
                            item.meta.get(VIDEO_METADATA_KEY),
                            fps=self.config.fps,
                            min_frames=self.config.min_frames,
                            max_frames=self.config.max_frames,
                            height=self.config.height,
                            width=self.config.width,
                        )
                        num_frames = len(pil_frames)
                        if num_frames % _TIME_DIVISION_FACTOR != _TIME_DIVISION_REMAINDER:
                            raise ValueError(
                                f"MiniMax-H3 video frame count {num_frames} must satisfy (N - 5) % 17 == 0."
                            )
                        frame_tensors = [
                            torch.from_numpy(np.array(f, dtype=np.float32)).permute(2, 0, 1).mul_(1.0 / 255.0)
                            for f in pil_frames
                        ]
                        video_tensor = torch.stack(frame_tensors, dim=1).contiguous()  # (3, T, H, W)
                        height, width = int(video_tensor.shape[2]), int(video_tensor.shape[3])
                        item.value = video_tensor
                        item.meta[VIDEO_PREPARED_KEY] = True

                    item.meta[NUM_FRAMES_KEY] = num_frames
                    item.meta[_OMNI_TOKEN_LEN] = self._video_token_count(num_frames, height, width)

                    if (
                        item.role == "assistant"
                        and not inference
                        and self.config.use_keyframe_condition
                        and self.config.keyframe_indices
                        and not has_user_keyframes
                        and not item.meta.get(KEYFRAMES_EXTRACTED_KEY)
                    ):
                        for kf_pos, kf_idx in enumerate(self.config.keyframe_indices):
                            if not -num_frames <= kf_idx < num_frames:
                                raise ValueError(f"keyframe index {kf_idx} out of range for {num_frames} frames.")
                            kf_tensor = video_tensor[:, kf_idx].contiguous()
                            extracted_keyframes.append(
                                ConversationItem(
                                    type="image",
                                    value=kf_tensor,
                                    role="user",
                                    meta={
                                        COND_KIND_KEY: "keyframe",
                                        KEYFRAME_INDICES_KEY: kf_idx,
                                        REF_INDEX_KEY: kf_pos,
                                        IMAGE_PREPARED_KEY: True,
                                        _OMNI_TOKEN_LEN: self._image_token_count(height, width),
                                    },
                                )
                            )
                        item.meta[KEYFRAMES_EXTRACTED_KEY] = True
                        has_user_keyframes = True

                elif item.type == "image" and item.role == "user":
                    if item.meta.get(VIDEO_LATENT_KEY):
                        continue
                    default_kind = "keyframe" if self.config.use_keyframe_condition else "ref_image"
                    cond_kind = item.meta.get(COND_KIND_KEY, default_kind)
                    target_h = self.config.height if cond_kind == "keyframe" else None
                    target_w = self.config.width if cond_kind == "keyframe" else None
                    if not (item.meta.get(IMAGE_PREPARED_KEY) and torch.is_tensor(item.value)):
                        item.value = _image_to_float_tensor(item.value, height=target_h, width=target_w)
                        item.meta[IMAGE_PREPARED_KEY] = True
                    h, w = int(item.value.shape[-2]), int(item.value.shape[-1])
                    item.meta[_OMNI_TOKEN_LEN] = self._image_token_count(h, w)

            if extracted_keyframes:
                sample.extend(extracted_keyframes)
