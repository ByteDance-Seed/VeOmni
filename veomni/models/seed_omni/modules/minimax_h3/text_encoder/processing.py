"""CPU preprocessor for the MiniMax-H3 Qwen3-VL text encoder module."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

from veomni.data.seed_omni.utils.media_metadata import VIDEO_METADATA_KEY
from veomni.data.seed_omni.utils.video import VideoInputs

from ....utils.conversation import _OMNI_TOKEN_LEN, ConversationItem
from ...module_processing_base import ModulePreprocessorBase
from ..item_meta import (
    COND_KIND_KEY,
    IMAGE_PREPARED_KEY,
    KEYFRAME_INDICES_KEY,
    KEYFRAMES_EXTRACTED_KEY,
    NEG_TEXT_TOKEN_TAGS_KEY,
    REF_INDEX_KEY,
    TEXT_ENCODED_KEY,
    TEXT_TOKEN_TAGS_KEY,
    VIDEO_PREPARED_KEY,
)
from .configuration import MiniMaxH3TextEncoderConfig


VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
IMAGE_PAD = "<|image_pad|>"
VIDEO_PAD = "<|video_pad|>"

PRESENTATION_TEXT_TAG = 1
PRESENTATION_VIDEO_TAG = 0

QWEN_VIDEO_SAMPLE_FPS = 2.0
QWEN_TEMPORAL_PATCH = 2
MINIMAX_SUPPORTED_FPS = 24


def resize_reference(image: Image.Image, min_short_edge: int, max_short_edge: int) -> Image.Image:
    """Bound the reference short edge while preserving its aspect ratio."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    short_edge = min(image.size)
    if short_edge < 32:
        raise ValueError(f"A reference image needs at least 32 pixels on each side, got {image.size}.")
    if min_short_edge <= short_edge <= max_short_edge:
        return image
    scale = (min_short_edge if short_edge < min_short_edge else max_short_edge) / short_edge
    size = tuple(max(32, round(side * scale / 32) * 32) for side in image.size)
    return image if size == image.size else image.resize(size, Image.Resampling.BICUBIC)


def image_token_counts(processor: Any, images: list[Image.Image]):
    vision = processor.image_processor(images=images, return_tensors="pt")
    merge = int(processor.image_processor.merge_size) ** 2
    counts = [int(vision["image_grid_thw"][i].prod().item()) // merge for i in range(len(images))]
    return vision["pixel_values"], vision["image_grid_thw"], counts


def video_token_counts(processor: Any, videos: list[np.ndarray], timestamps_per_video: list[list[float]]):
    vout = processor.video_processor(videos=videos, do_sample_frames=False, return_tensors="pt")
    grid = vout["video_grid_thw"]
    merge = int(processor.image_processor.merge_size) ** 2
    block_counts, block_timestamps = [], []
    for index, timestamps in enumerate(timestamps_per_video):
        n_blocks = int(grid[index, 0])
        per_block = int(grid[index, 1]) * int(grid[index, 2]) // merge
        block_counts.append([per_block] * n_blocks)
        block_timestamps.append([float(t) for t in timestamps])
    return vout["pixel_values_videos"], grid, block_counts, block_timestamps


def _text_ids(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def _vision_block_ids(tokenizer: Any, pad_token: str, count: int) -> list[int]:
    return (
        [tokenizer.convert_tokens_to_ids(VISION_START)]
        + [tokenizer.convert_tokens_to_ids(pad_token)] * int(count)
        + [tokenizer.convert_tokens_to_ids(VISION_END)]
    )


class _Presentation:
    def __init__(self) -> None:
        self.ids: list[int] = []
        self.tags: list[int] = []

    def text(self, token_ids: list[int]) -> None:
        self.ids += token_ids
        self.tags += [PRESENTATION_TEXT_TAG] * len(token_ids)

    def vision(self, token_ids: list[int]) -> None:
        self.ids += token_ids
        self.tags += [PRESENTATION_VIDEO_TAG] * len(token_ids)

    def build(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (torch.tensor(self.ids, dtype=torch.long), torch.tensor(self.tags, dtype=torch.long))


def presentation_t2va(tokenizer: Any, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
    presentation = _Presentation()
    presentation.text(_text_ids(tokenizer, prompt))
    return presentation.build()


def presentation_fl2va(tokenizer: Any, prompt: str, counts: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    presentation = _Presentation()
    for index, count in enumerate(counts, start=1):
        presentation.text(_text_ids(tokenizer, f"<Picture {index}>: "))
        presentation.vision(_vision_block_ids(tokenizer, IMAGE_PAD, count))
    presentation.text(_text_ids(tokenizer, prompt))
    return presentation.build()


def presentation_ref2va(
    tokenizer: Any,
    prompt: str,
    condition_labels: list[tuple[str, int]],
    counts: list[int],
    video_block_token_counts: list[list[int]],
    video_block_timestamps: list[list[float]],
) -> tuple[torch.Tensor, torch.Tensor]:
    if not prompt:
        raise ValueError("prompt must be non-empty")
    presentation = _Presentation()
    image_seen = 0
    video_seen = 0
    for cond_type, ordinal in condition_labels:
        if cond_type == "image":
            image_seen += 1
            if image_seen > len(counts):
                raise ValueError("image_token_count required for an image reference")
            count = int(counts[image_seen - 1])
            if count <= 0:
                raise ValueError("image_token_count required for an image reference")
            presentation.text(_text_ids(tokenizer, f"<Picture {ordinal}>: "))
            presentation.vision(_vision_block_ids(tokenizer, IMAGE_PAD, count))
        elif cond_type == "audio":
            presentation.text(_text_ids(tokenizer, f"<Audio {ordinal}>: "))
        elif cond_type == "video":
            video_seen += 1
            if video_seen > len(video_block_token_counts):
                raise ValueError("video reference requires block token counts and timestamps")
            v_counts = video_block_token_counts[video_seen - 1]
            timestamps = video_block_timestamps[video_seen - 1]
            if not v_counts or len(v_counts) != len(timestamps):
                raise ValueError("video block token counts and timestamps must align")
            presentation.text(_text_ids(tokenizer, f"<Video {ordinal}>: "))
            for count, timestamp in zip(v_counts, timestamps):
                if int(count) <= 0:
                    raise ValueError("video block token count must be positive")
                presentation.text(_text_ids(tokenizer, f"<{timestamp:.1f} seconds>"))
                presentation.vision(_vision_block_ids(tokenizer, VIDEO_PAD, count))
        else:
            raise ValueError(f"unsupported ref2va condition type {cond_type!r}")
    if image_seen != len(counts):
        raise ValueError("unused image_token_count entries")
    if video_seen != len(video_block_token_counts):
        raise ValueError("unused video block token count entries")
    presentation.text(_text_ids(tokenizer, prompt))
    return presentation.build()


def sample_qwen_video_frames(frames: list[Image.Image]) -> tuple[list[Image.Image], list[float]]:
    ratio = MINIMAX_SUPPORTED_FPS / QWEN_VIDEO_SAMPLE_FPS
    indices: list[int] = []
    cursor = 0.0
    while True:
        idx = int(round(cursor))
        if idx >= len(frames):
            break
        if not indices or idx > indices[-1]:
            indices.append(idx)
        cursor += ratio
    if not indices:
        raise ValueError("no frames sampled for the Qwen video presentation")
    ts = [i / QWEN_VIDEO_SAMPLE_FPS for i in range(len(indices))]
    pad = (-len(ts)) % QWEN_TEMPORAL_PATCH
    ts = ts + [ts[-1]] * pad
    block_timestamps = [(ts[i] + ts[i + QWEN_TEMPORAL_PATCH - 1]) / 2 for i in range(0, len(ts), QWEN_TEMPORAL_PATCH)]
    return [frames[i] for i in indices], block_timestamps


def prepare_ref_prompt(processor: Any, tokenizer: Any, prompt: str, ref_blocks: list[dict[str, Any]]):
    """Build the native Ref2VA presentation from ordered, prepared references."""
    pixel_values = image_grid_thw = pixel_values_videos = video_grid_thw = None
    counters = {"image": 0, "audio": 0, "video": 0}
    images, videos, timestamps_per_video, condition_labels = [], [], [], []
    for block in ref_blocks:
        kind = block["kind"]
        if kind == "image":
            counters["image"] += 1
            condition_labels.append(("image", counters["image"]))
            images.append(block["prepared_image"])
        elif kind == "audio":
            counters["audio"] += 1
            condition_labels.append(("audio", counters["audio"]))
        elif kind in ("video", "video_audio"):
            if int(block["ref_audio_t"]) > 0:
                counters["audio"] += 1
                condition_labels.append(("audio", counters["audio"]))
            counters["video"] += 1
            condition_labels.append(("video", counters["video"]))
            sampled, timestamps = sample_qwen_video_frames(block["prepared_frames"])
            videos.append(np.stack([np.asarray(f) for f in sampled]))
            timestamps_per_video.append(timestamps)
        else:
            raise ValueError(f"unknown reference kind: {kind}")
    image_counts, video_counts, video_timestamps = [], [], []
    if images:
        pixel_values, image_grid_thw, image_counts = image_token_counts(processor, images)
    if videos:
        pixel_values_videos, video_grid_thw, video_counts, video_timestamps = video_token_counts(
            processor, videos, timestamps_per_video
        )
    input_ids, text_token_tags = presentation_ref2va(
        tokenizer, prompt, condition_labels, image_counts, video_counts, video_timestamps
    )
    return input_ids, text_token_tags, pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw


def _tensor_to_pil(tensor: torch.Tensor | Image.Image) -> Image.Image:
    if isinstance(tensor, Image.Image):
        return tensor.convert("RGB")
    t = tensor.detach().cpu()
    if t.ndim == 4:
        t = t[0]
    if t.dtype == torch.uint8:
        arr = t.permute(1, 2, 0).numpy()
    else:
        arr = (t.float().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def resize_and_center_crop_pil(image: Image.Image, height: int, width: int) -> Image.Image:
    image = image.convert("RGB")
    w, h = image.size
    scale = max(width / w, height / h)
    image = TF.resize(
        image,
        (round(h * scale), round(w * scale)),
        interpolation=TF.InterpolationMode.BILINEAR,
    )
    return TF.center_crop(image, (height, width))


def sample_and_resize_video_frames(
    video_value: Any,
    metadata: Any,
    *,
    fps: float,
    min_frames: int,
    max_frames: int,
    height: int,
    width: int,
) -> list[Image.Image]:
    """Sample frames at ``fps`` and align frame count to ``17n + 5``."""
    frames_tensor = video_value.video if isinstance(video_value, VideoInputs) else video_value
    if not torch.is_tensor(frames_tensor):
        raise TypeError(f"Expected decoded video tensor, got {type(frames_tensor).__name__}.")
    if frames_tensor.ndim != 4:
        raise ValueError(f"Expected 4-D video tensor, got shape {tuple(frames_tensor.shape)}.")

    # Already prepared as (3, T, H, W) float32 in [0, 1] by video_vae preprocessor.
    if frames_tensor.shape[0] == 3 and frames_tensor.dtype.is_floating_point:
        return [_tensor_to_pil(frames_tensor[:, idx]) for idx in range(frames_tensor.shape[1])]

    # Raw decoded frames (T, 3, H, W) uint8 from fetch_videos.
    total_decoded = int(frames_tensor.shape[0])
    source_fps = float(getattr(metadata, "fps", fps) or fps) if metadata is not None else float(fps)
    frames_indices = getattr(metadata, "frames_indices", None) if metadata is not None else None
    total_source = int(getattr(metadata, "total_num_frames", total_decoded)) if metadata is not None else total_decoded

    if frames_indices is not None and len(frames_indices) == total_decoded:
        decoded_map = {int(src): pos for pos, src in enumerate(frames_indices)}
        duration = total_source / source_fps
        available = math.floor(duration * fps)
    else:
        decoded_map = None
        available = total_decoded

    n_frames = min(max_frames, max(min_frames, 5))
    if available < n_frames:
        n_frames = int(available)
        if n_frames < 5:
            raise ValueError(
                f"Video clip is too short: {n_frames} frames available at {fps:g} fps; "
                "MiniMax-H3 needs at least 5 frames ((N - 5) % 17 == 0)."
            )
        while n_frames > 1 and n_frames % 17 != 5:
            n_frames -= 1

    if decoded_map is not None:
        desired_src = [min(total_source - 1, int(round(i / fps * source_fps))) for i in range(n_frames)]
        selected_positions = []
        for src_idx in desired_src:
            if src_idx in decoded_map:
                selected_positions.append(decoded_map[src_idx])
            else:
                nearest = min(range(total_decoded), key=lambda p: abs(int(frames_indices[p]) - src_idx))
                selected_positions.append(nearest)
    else:
        selected_positions = [min(total_decoded - 1, i) for i in range(n_frames)]

    return [
        resize_and_center_crop_pil(_tensor_to_pil(frames_tensor[pos]), height, width) for pos in selected_positions
    ]


def _build_image_presentation(
    processor: Any,
    tokenizer: Any,
    prompt: str,
    reference_images: list[Image.Image] | None,
    max_length: int,
) -> dict[str, Any]:
    token_ids: list[int] = []
    token_tags: list[int] = []
    pixel_values = None
    image_grid_thw = None

    def _local_text_ids(text: str) -> list[int]:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        return ids[:max_length]

    if reference_images:
        vision = processor.image_processor(images=reference_images, return_tensors="pt")
        pixel_values = vision["pixel_values"]
        image_grid_thw = vision["image_grid_thw"]
        merge_size = int(processor.image_processor.merge_size) ** 2
        v_start = tokenizer.convert_tokens_to_ids(VISION_START)
        i_pad = tokenizer.convert_tokens_to_ids(IMAGE_PAD)
        v_end = tokenizer.convert_tokens_to_ids(VISION_END)
        for idx, grid in enumerate(image_grid_thw):
            label_ids = _local_text_ids(f"Picture {idx + 1}: ")
            vision_ids = [v_start] + [i_pad] * (int(grid.prod()) // merge_size) + [v_end]
            token_ids += label_ids + vision_ids
            token_tags += [PRESENTATION_TEXT_TAG] * len(label_ids)
            token_tags += [PRESENTATION_VIDEO_TAG] * len(vision_ids)

    prompt_ids = _local_text_ids(prompt)
    token_ids += prompt_ids
    token_tags += [PRESENTATION_TEXT_TAG] * len(prompt_ids)
    ids_tensor = torch.tensor(token_ids, dtype=torch.long)
    return {
        "input_ids": ids_tensor,
        "attention_mask": torch.ones_like(ids_tensor),
        "text_token_tags": torch.tensor(token_tags, dtype=torch.long),
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
        "pixel_values_videos": None,
        "video_grid_thw": None,
    }


def _build_av_presentation(
    processor: Any,
    tokenizer: Any,
    prompt: str,
    *,
    keyframes: list[Image.Image] | None = None,
    ref_blocks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    pixel_values = image_grid_thw = pixel_values_videos = video_grid_thw = None
    if ref_blocks:
        input_ids, tags, pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw = prepare_ref_prompt(
            processor, tokenizer, prompt, ref_blocks
        )
    elif keyframes:
        pixel_values, image_grid_thw, counts = image_token_counts(processor, keyframes)
        input_ids, tags = presentation_fl2va(tokenizer, prompt, counts)
    else:
        input_ids, tags = presentation_t2va(tokenizer, prompt)
    return {
        "input_ids": input_ids.long(),
        "attention_mask": torch.ones_like(input_ids, dtype=torch.long),
        "text_token_tags": tags.view(-1).long(),
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
        "pixel_values_videos": pixel_values_videos,
        "video_grid_thw": video_grid_thw,
    }


class MiniMaxH3TextEncoderPreprocessor(ModulePreprocessorBase):
    """CPU preprocessor building Qwen3-VL inputs for T2VA, FL2VA, Ref2VA, T2I, and I2I."""

    def __init__(
        self,
        config: MiniMaxH3TextEncoderConfig,
        processor: Any = None,
        tokenizer: Any = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        self.config = config
        self._processor = processor
        self._tokenizer = tokenizer if tokenizer is not None else getattr(processor, "tokenizer", None)

    @classmethod
    def from_pretrained(
        cls,
        module_path: str,
        *,
        config_overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> MiniMaxH3TextEncoderPreprocessor:
        from transformers import AutoProcessor, AutoTokenizer

        config = MiniMaxH3TextEncoderConfig.from_pretrained(module_path, model_config=config_overrides)
        processor = None
        tokenizer = None
        try:
            processor = AutoProcessor.from_pretrained(module_path, local_files_only=True)
            tokenizer = getattr(processor, "tokenizer", None)
        except Exception:
            try:
                tokenizer = AutoTokenizer.from_pretrained(module_path, local_files_only=True)
            except Exception:
                tokenizer = None
        return cls(config, processor=processor, tokenizer=tokenizer, **kwargs)

    def _collect_ref_blocks(self, sample: list[ConversationItem]) -> list[dict[str, Any]]:
        grouped: dict[int, dict[str, Any]] = {}
        next_fallback_idx = 0
        for item in sample:
            if item.role != "user" or item.is_dummy or item.type == "text":
                continue
            kind = item.meta.get(COND_KIND_KEY)
            if kind is None:
                kind = f"ref_{item.type}"
            if kind == "keyframe":
                continue
            idx = item.meta.get(REF_INDEX_KEY)
            if idx is None:
                idx = next_fallback_idx
                next_fallback_idx += 1
            entry = grouped.setdefault(int(idx), {})
            if kind == "ref_image":
                entry["kind"] = "image"
                entry["prepared_image"] = _tensor_to_pil(item.value)
            elif kind == "ref_audio":
                entry["kind"] = "audio"
                entry["ref_audio_t"] = 1
            elif kind == "ref_video":
                entry["kind"] = "video"
                entry["ref_audio_t"] = 0
                entry["prepared_frames"] = sample_and_resize_video_frames(
                    item.value,
                    item.meta.get(VIDEO_METADATA_KEY),
                    fps=self.config.fps,
                    min_frames=self.config.min_frames,
                    max_frames=self.config.max_frames,
                    height=self.config.height,
                    width=self.config.width,
                )
            elif kind == "ref_video_audio":
                entry["kind"] = "video_audio"
                if item.type == "video":
                    entry.setdefault("ref_audio_t", 0)
                    entry["prepared_frames"] = sample_and_resize_video_frames(
                        item.value,
                        item.meta.get(VIDEO_METADATA_KEY),
                        fps=self.config.fps,
                        min_frames=self.config.min_frames,
                        max_frames=self.config.max_frames,
                        height=self.config.height,
                        width=self.config.width,
                    )
                elif item.type == "audio":
                    entry["ref_audio_t"] = 1
        return [grouped[k] for k in sorted(grouped)]

    def _collect_fl2va_keyframes(self, sample: list[ConversationItem], *, inference: bool) -> list[Image.Image] | None:
        if not self.config.use_keyframe_condition or not self.config.keyframe_indices:
            return None
        user_images = [
            item
            for item in sample
            if item.role == "user"
            and item.type == "image"
            and not item.is_dummy
            and item.meta.get(COND_KIND_KEY, "keyframe") == "keyframe"
        ]
        if user_images:
            return [
                resize_and_center_crop_pil(_tensor_to_pil(item.value), self.config.height, self.config.width)
                for item in user_images
            ]
        if inference:
            return None
        target_videos = [
            item for item in sample if item.role == "assistant" and item.type == "video" and not item.is_dummy
        ]
        if not target_videos:
            return None
        video_item = target_videos[0]
        pil_frames = sample_and_resize_video_frames(
            video_item.value,
            video_item.meta.get(VIDEO_METADATA_KEY),
            fps=self.config.fps,
            min_frames=self.config.min_frames,
            max_frames=self.config.max_frames,
            height=self.config.height,
            width=self.config.width,
        )
        # Cache resized frames onto the video item so minimax_h3_video_vae skips redundant resizing.
        if not video_item.meta.get(VIDEO_PREPARED_KEY):
            frame_tensors = [
                torch.from_numpy(np.array(f, dtype=np.float32)).permute(2, 0, 1).mul_(1.0 / 255.0) for f in pil_frames
            ]
            video_item.value = torch.stack(frame_tensors, dim=1).contiguous()  # (3, T, H, W)
            video_item.meta[VIDEO_PREPARED_KEY] = True

        keyframes: list[Image.Image] = []
        for idx in self.config.keyframe_indices:
            if not -len(pil_frames) <= idx < len(pil_frames):
                raise ValueError(f"keyframe index {idx} out of range for {len(pil_frames)} frames.")
            keyframes.append(pil_frames[idx])

        # Materialize extracted keyframes as user image items once so video_vae encodes them too.
        if not video_item.meta.get(KEYFRAMES_EXTRACTED_KEY):
            for kf_pos, (kf_idx, kf_img) in enumerate(zip(self.config.keyframe_indices, keyframes)):
                kf_tensor = torch.from_numpy(np.array(kf_img, dtype=np.float32)).permute(2, 0, 1).mul_(1.0 / 255.0)
                sample.append(
                    ConversationItem(
                        type="image",
                        value=kf_tensor,
                        role="user",
                        meta={
                            COND_KIND_KEY: "keyframe",
                            KEYFRAME_INDICES_KEY: kf_idx,
                            REF_INDEX_KEY: kf_pos,
                            IMAGE_PREPARED_KEY: True,
                        },
                    )
                )
            video_item.meta[KEYFRAMES_EXTRACTED_KEY] = True
        return keyframes

    def preprocess_prompt_item(
        self,
        sample: list[ConversationItem],
        text_item: ConversationItem,
        *,
        inference: bool = False,
        negative_prompt: str | None = None,
    ) -> dict[str, Any]:
        if self._tokenizer is None:
            raise ValueError(
                "MiniMaxH3TextEncoderPreprocessor requires a tokenizer/processor bound from the checkpoint."
            )
        prompt = text_item.value
        if not isinstance(prompt, str):
            raise TypeError(f"Expected string prompt on text item, got {type(prompt).__name__}.")

        mode = self.config.task_mode
        if mode in ("t2i", "i2i"):
            user_images = [
                item for item in sample if item.role == "user" and item.type == "image" and not item.is_dummy
            ]
            ref_images = [resize_reference(_tensor_to_pil(item.value), 1024, 1024) for item in user_images]
            payload = _build_image_presentation(
                self._processor,
                self._tokenizer,
                prompt,
                ref_images or None,
                self.config.max_sequence_length,
            )
            return payload

        ref_blocks = self._collect_ref_blocks(sample) if mode == "ref2va" else None
        keyframes = None if ref_blocks else self._collect_fl2va_keyframes(sample, inference=inference)
        payload = _build_av_presentation(
            self._processor,
            self._tokenizer,
            prompt,
            keyframes=keyframes,
            ref_blocks=ref_blocks,
        )

        need_negative = (not inference and self.config.enable_unconditional) or (negative_prompt is not None)
        if need_negative:
            neg_text = self.config.negative_prompt if negative_prompt is None else negative_prompt
            neg_keyframes = None if self.config.drop_visual_in_negative else keyframes
            neg_refs = None if self.config.drop_visual_in_negative else ref_blocks
            payload["negative"] = _build_av_presentation(
                self._processor,
                self._tokenizer,
                neg_text,
                keyframes=neg_keyframes,
                ref_blocks=neg_refs,
            )
        return payload

    def preprocess_conversations(
        self,
        conversation_list: list[list[ConversationItem]],
        inference: bool = False,
        **kwargs: Any,
    ) -> None:
        del kwargs
        for sample in conversation_list or []:
            text_items = [item for item in sample if item.type == "text" and not item.is_dummy]
            for text_item in text_items:
                if text_item.meta.get(TEXT_ENCODED_KEY):
                    continue
                if isinstance(text_item.value, dict) and "input_ids" in text_item.value:
                    continue
                payload = self.preprocess_prompt_item(sample, text_item, inference=inference)
                text_item.value = payload
                text_item.meta[_OMNI_TOKEN_LEN] = int(payload["input_ids"].shape[0])
                text_item.meta[TEXT_TOKEN_TAGS_KEY] = payload["text_token_tags"]
                if "negative" in payload:
                    text_item.meta[NEG_TEXT_TOKEN_TAGS_KEY] = payload["negative"]["text_token_tags"]
