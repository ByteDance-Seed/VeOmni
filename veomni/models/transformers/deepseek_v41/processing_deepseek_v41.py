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

"""Monolithic HuggingFace-style processor for DeepSeek-V4.1 multimodal SFT."""

from __future__ import annotations

import json
import os
from typing import Any

import torch
from PIL import Image
from transformers import AutoTokenizer, BatchFeature, ProcessorMixin

from ...seed_omni.modules.deepseek_v41.vision.processing import (
    DeepseekV41VisionImageProcessor,
    num_image_tokens,
)


DEFAULT_IMAGE_TOKEN = "<｜deepseek_image｜>"
DEFAULT_IMAGE_TOKEN_ID = 129264


def _load_pil_image(item: Any) -> Image.Image:
    if isinstance(item, Image.Image):
        return item
    if isinstance(item, str):
        return Image.open(item)
    if isinstance(item, dict):
        if "image" in item and item["image"] is not None:
            return _load_pil_image(item["image"])
        if "url" in item and item["url"] is not None:
            return _load_pil_image(item["url"])
        if "path" in item and item["path"] is not None:
            return _load_pil_image(item["path"])
        if "bytes" in item and item["bytes"] is not None:
            import io

            return Image.open(io.BytesIO(item["bytes"]))
    raise TypeError(f"Unsupported image input type for DeepseekV41Processor: {type(item)!r}")


def _extract_images_and_clean_messages(
    conversation: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    """Strip image payloads into a flat PIL list while preserving template placeholders."""
    cleaned: list[dict[str, Any]] = []
    images: list[Image.Image] = []
    for msg in conversation:
        content = msg.get("content")
        if isinstance(content, list):
            new_content = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image":
                    images.append(_load_pil_image(part))
                    new_content.append({"type": "image"})
                else:
                    new_content.append(part)
            cleaned.append({**msg, "content": new_content})
        else:
            cleaned.append(msg)
    return cleaned, images


class DeepseekV41Processor(ProcessorMixin):
    """Processor pairing DeepSeek-V4.1's ViT image preprocessor with its tokenizer.

    Expands each ``<｜deepseek_image｜>`` placeholder in text to the exact number of
    image span tokens ``n_llm_h * (n_llm_w + 1) + 2`` produced by
    :class:`DeepseekV41VisionImageProcessor`, and emits fixed-trailing-shape
    ``pixel_values`` ``[total_patches, 3, patch_size, patch_size]`` and
    ``image_grid_hw`` ``[num_images, 2]`` tensors so standard VLM datasets
    (including verl's ``MultiTurnSFTDataset``) can concatenate them across turns
    and samples along ``dim=0``.
    """

    attributes = ["image_processor", "tokenizer"]
    image_processor_class = "DeepseekV41VisionImageProcessor"
    tokenizer_class = "AutoTokenizer"

    def __init__(
        self,
        image_processor: DeepseekV41VisionImageProcessor,
        tokenizer: Any,
        image_token: str | None = None,
        image_token_id: int = DEFAULT_IMAGE_TOKEN_ID,
    ) -> None:
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.image_token_id = int(image_token_id)
        if image_token is None:
            resolved = tokenizer.convert_ids_to_tokens(self.image_token_id) if tokenizer is not None else None
            image_token = resolved if isinstance(resolved, str) and resolved else DEFAULT_IMAGE_TOKEN
        self.image_token = image_token
        self.chat_template = getattr(tokenizer, "chat_template", None)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike,
        **kwargs: Any,
    ) -> DeepseekV41Processor:
        tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path, **kwargs)
        config_path = os.path.join(os.fspath(pretrained_model_name_or_path), "config.json")
        vision_cfg: dict[str, Any] = {}
        image_token_id = DEFAULT_IMAGE_TOKEN_ID
        if os.path.isfile(config_path):
            with open(config_path, encoding="utf-8") as f:
                raw_cfg = json.load(f)
            vision_cfg = raw_cfg.get("vision_config") or {}
            image_token_id = int(raw_cfg.get("image_token_id", DEFAULT_IMAGE_TOKEN_ID))

        image_processor = DeepseekV41VisionImageProcessor(
            patch_size=int(vision_cfg.get("patch_size", 14)),
            downsample_ratio=int(vision_cfg.get("downsample_ratio", 3)),
            max_image_tokens=int(vision_cfg.get("max_image_tokens", 1024)),
            min_pixels=int(vision_cfg.get("min_pixels", 295936)),
        )
        return cls(
            image_processor=image_processor,
            tokenizer=tokenizer,
            image_token_id=image_token_id,
        )

    def _expand_image_tokens(self, texts: list[str], span_lengths: list[int]) -> list[str]:
        idx = 0
        expanded: list[str] = []
        placeholder = self.image_token
        for text in texts:
            parts = text.split(placeholder)
            if len(parts) == 1:
                expanded.append(text)
                continue
            out = [parts[0]]
            for part in parts[1:]:
                if idx >= len(span_lengths):
                    raise ValueError(
                        f"Text contains more {placeholder!r} placeholders than provided images ({len(span_lengths)})."
                    )
                out.append(placeholder * span_lengths[idx])
                out.append(part)
                idx += 1
            expanded.append("".join(out))
        if idx != len(span_lengths):
            raise ValueError(
                f"Provided {len(span_lengths)} images but text contained only {idx} {placeholder!r} placeholders."
            )
        return expanded

    def __call__(
        self,
        text: str | list[str] | None = None,
        images: Image.Image | list[Image.Image] | None = None,
        padding: bool | str = False,
        truncation: bool | str = False,
        max_length: int | None = None,
        add_special_tokens: bool = True,
        return_tensors: str | None = "pt",
        **kwargs: Any,
    ) -> BatchFeature:
        if text is None:
            raise ValueError("DeepseekV41Processor requires `text`.")

        single_text = isinstance(text, str)
        texts = [text] if single_text else list(text)

        pixel_values: torch.Tensor | None = None
        image_grid_hw: torch.Tensor | None = None
        if images is not None:
            image_list = [images] if isinstance(images, Image.Image) else list(images)
            if image_list:
                patches_list: list[torch.Tensor] = []
                grids_list: list[list[int]] = []
                span_lengths: list[int] = []
                for img in image_list:
                    pil_img = _load_pil_image(img)
                    patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = self.image_processor.preprocess_one(pil_img)
                    patches_list.append(patches)
                    grids_list.append([int(n_vit_h), int(n_vit_w)])
                    span_lengths.append(num_image_tokens(n_llm_h, n_llm_w))
                texts = self._expand_image_tokens(texts, span_lengths)
                pixel_values = torch.cat(patches_list, dim=0)
                image_grid_hw = torch.tensor(grids_list, dtype=torch.long)

        tok_input: str | list[str] = texts[0] if (single_text and return_tensors is None) else texts
        encoded = self.tokenizer(
            tok_input,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            add_special_tokens=add_special_tokens,
            return_tensors=return_tensors,
        )
        data = dict(encoded)
        if pixel_values is not None and image_grid_hw is not None:
            data["pixel_values"] = pixel_values
            data["image_grid_hw"] = image_grid_hw
        return BatchFeature(data=data, tensor_type=return_tensors)

    def apply_chat_template(
        self,
        conversation: list[dict[str, Any]] | list[list[dict[str, Any]]],
        chat_template: str | None = None,
        add_generation_prompt: bool = False,
        tokenize: bool = False,
        padding: bool | str = False,
        truncation: bool = False,
        max_length: int | None = None,
        return_tensors: str | None = None,
        return_dict: bool = False,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> Any:
        is_batched = bool(conversation) and isinstance(conversation[0], (list, tuple))
        conversations = list(conversation) if is_batched else [conversation]

        rendered_texts: list[str] = []
        all_images: list[Image.Image] = []
        template_kwargs = dict(kwargs)
        if chat_template is not None:
            template_kwargs["chat_template"] = chat_template
        if tools is not None:
            template_kwargs["tools"] = tools

        for conv in conversations:
            clean_conv, conv_images = _extract_images_and_clean_messages(list(conv))
            rendered = self.tokenizer.apply_chat_template(
                clean_conv,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                **template_kwargs,
            )
            rendered_texts.append(rendered)
            all_images.extend(conv_images)

        if not tokenize:
            return rendered_texts if is_batched else rendered_texts[0]

        batch_text: str | list[str] = rendered_texts if is_batched else rendered_texts[0]
        if return_dict:
            return self(
                text=rendered_texts if (is_batched or return_tensors is not None) else rendered_texts[0],
                images=all_images or None,
                padding=padding,
                truncation=truncation,
                max_length=max_length,
                add_special_tokens=False,
                return_tensors=return_tensors,
            )

        out = self(
            text=batch_text,
            images=all_images or None,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            add_special_tokens=False,
            return_tensors=return_tensors,
        )
        return out["input_ids"]

    def batch_decode(self, *args: Any, **kwargs: Any):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args: Any, **kwargs: Any):
        return self.tokenizer.decode(*args, **kwargs)


__all__ = ["DeepseekV41Processor"]
