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

"""Monolithic HuggingFace-style processor for DeepSeek-V4.1 multimodal SFT/RL."""

from __future__ import annotations

import json
import os
from typing import Any

import torch
from PIL import Image
from transformers import AutoTokenizer, BatchFeature, ProcessorMixin

from ...seed_omni.modules.deepseek_v41.text_encoder.chat_template import DeepseekV41ChatTemplate
from ...seed_omni.modules.deepseek_v41.vision.processing import (
    DeepseekV41VisionImageProcessor,
    num_image_tokens,
)
from ...seed_omni.utils.conversation import ConversationItem


DEFAULT_IMAGE_TOKEN = "<｜deepseek_image｜>"
DEFAULT_IMAGE_TOKEN_ID = 129264


def _load_pil_image(item: Any) -> Image.Image:
    if isinstance(item, Image.Image):
        return item
    if isinstance(item, str):
        if item.startswith("data:"):
            import base64
            import io

            header, _, payload = item.partition(",")
            if ";base64" not in header or not payload:
                raise ValueError(f"Unsupported data URI for DeepseekV41Processor image: {header!r}")
            return Image.open(io.BytesIO(base64.b64decode(payload)))
        if item.startswith("file://"):
            return Image.open(item[len("file://") :])
        if item.startswith(("http://", "https://")):
            from transformers.image_utils import load_image

            return load_image(item)
        return Image.open(item)
    if isinstance(item, dict):
        if "image" in item and item["image"] is not None:
            return _load_pil_image(item["image"])
        if "image_url" in item and item["image_url"] is not None:
            return _load_pil_image(item["image_url"])
        if "url" in item and item["url"] is not None:
            return _load_pil_image(item["url"])
        if "path" in item and item["path"] is not None:
            return _load_pil_image(item["path"])
        if "bytes" in item and item["bytes"] is not None:
            import io

            return Image.open(io.BytesIO(item["bytes"]))
    raise TypeError(f"Unsupported image input type for DeepseekV41Processor: {type(item)!r}")


def _openai_messages_to_conversation_items(
    conversation: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[list[ConversationItem], list[Image.Image]]:
    """Convert OpenAI-format messages into SeedOmni ``ConversationItem`` rows + PIL images.

    The released DeepSeek-V4.1 checkpoint has no Jinja ``chat_template``, so the
    processor routes through :class:`DeepseekV41ChatTemplate` instead of
    ``tokenizer.apply_chat_template``.
    """
    items: list[ConversationItem] = []
    images: list[Image.Image] = []
    system_meta_seeded = False

    for msg in conversation:
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        meta: dict[str, Any] = {}

        if msg.get("thinking_mode") is not None:
            meta["thinking_mode"] = msg["thinking_mode"]
        if msg.get("reasoning_effort") is not None:
            meta["reasoning_effort"] = msg["reasoning_effort"]

        if role == "tool" and msg.get("tool_call_id") is not None:
            meta["tool_call_id"] = msg["tool_call_id"]

        if role == "system" and not system_meta_seeded:
            if tools is not None:
                meta["tools"] = tools
            if msg.get("response_format") is not None:
                meta["response_format"] = msg["response_format"]
            system_meta_seeded = True

        if role == "assistant":
            if msg.get("reasoning_content") is not None:
                meta["reasoning_content"] = msg["reasoning_content"]
            if msg.get("tool_calls") is not None:
                meta["tool_calls"] = msg["tool_calls"]

        if isinstance(content, list):
            first_item_meta = dict(meta)
            # Carry ``tool_call_id`` on every item in a multi-part tool message so
            # ``DeepseekV41ChatTemplate._split_user_turn_blocks`` keeps them in one
            # ``<tool_result>`` block and separates adjacent tool calls with different ids.
            part_base_meta = (
                {"tool_call_id": meta["tool_call_id"]} if role == "tool" and "tool_call_id" in meta else {}
            )
            for part in content:
                item_meta = {**part_base_meta, **first_item_meta}
                if isinstance(part, dict) and part.get("type") in ("image", "image_url"):
                    images.append(_load_pil_image(part))
                    items.append(
                        ConversationItem(
                            type="image",
                            value=None,
                            role=role if role != "system" else "user",
                            meta=item_meta,
                        )
                    )
                    first_item_meta = {}
                elif isinstance(part, dict) and part.get("type") == "text":
                    items.append(
                        ConversationItem(
                            type="text",
                            value=str(part.get("text", "")),
                            role=role,
                            meta=item_meta,
                        )
                    )
                    first_item_meta = {}
                elif isinstance(part, str):
                    items.append(ConversationItem(type="text", value=part, role=role, meta=item_meta))
                    first_item_meta = {}
                elif isinstance(part, dict):
                    raise ValueError(
                        f"Unsupported OpenAI content part type for DeepseekV41Processor: {part.get('type')!r}"
                    )
                else:
                    raise TypeError(f"Unsupported content part for DeepseekV41Processor: {type(part)!r}")
        else:
            items.append(ConversationItem(type="text", value=str(content or ""), role=role, meta=meta))

    if tools is not None and not system_meta_seeded:
        items.insert(0, ConversationItem(type="text", value="", role="system", meta={"tools": tools}))

    return items, images


def _conversation_items_to_text(items: list[ConversationItem], image_token: str) -> str:
    """Join templated items back to a string; image rows become ``image_token`` placeholders."""
    parts: list[str] = []
    for item in items:
        if item.is_dummy:
            continue
        if item.type == "image":
            parts.append(image_token)
        elif item.type == "text":
            parts.append(str(item.value))
    return "".join(parts)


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
        thinking_mode: str = "thinking",
        reasoning_effort: str | int | None = None,
        drop_thinking: bool = False,
    ) -> None:
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.image_token_id = int(image_token_id)
        if image_token is None:
            resolved = tokenizer.convert_ids_to_tokens(self.image_token_id) if tokenizer is not None else None
            image_token = resolved if isinstance(resolved, str) and resolved else DEFAULT_IMAGE_TOKEN
        self.image_token = image_token
        self.chat_template = getattr(tokenizer, "chat_template", None)
        # Deterministic RL/inference templating: preserve history reasoning by default.
        self._veomni_chat_template = DeepseekV41ChatTemplate(
            tokenizer,
            thinking_mode=thinking_mode,
            reasoning_effort=reasoning_effort,
            drop_thinking=drop_thinking,
        )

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
            max_wh_ratio=vision_cfg.get("max_wh_ratio"),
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
        expected_image_tokens = 0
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
                expected_image_tokens = sum(span_lengths)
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
        if pixel_values is not None and truncation:
            ids = encoded["input_ids"]
            if isinstance(ids, torch.Tensor):
                actual_image_tokens = int((ids == self.image_token_id).sum().item())
            elif ids and isinstance(ids[0], list):
                actual_image_tokens = sum(seq.count(self.image_token_id) for seq in ids)
            else:
                actual_image_tokens = list(ids).count(self.image_token_id)
            if actual_image_tokens != expected_image_tokens:
                raise ValueError(
                    f"Truncation cut image token spans ({actual_image_tokens} image tokens kept out of "
                    f"{expected_image_tokens}); disable truncation or increase max_length."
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
        thinking_mode: str | None = None,
        reasoning_effort: str | int | None = None,
        enable_thinking: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        del chat_template, kwargs  # Released checkpoint has no Jinja template to override.
        if enable_thinking is not None:
            mapped_mode = "thinking" if enable_thinking else "chat"
            if thinking_mode is not None and thinking_mode != mapped_mode:
                raise ValueError(
                    f"Conflicting thinking_mode={thinking_mode!r} and enable_thinking={enable_thinking!r}."
                )
            thinking_mode = mapped_mode
        is_batched = bool(conversation) and isinstance(conversation[0], (list, tuple))
        conversations = list(conversation) if is_batched else [conversation]

        gen_kwargs: dict[str, Any] = {}
        if thinking_mode is not None:
            gen_kwargs["thinking_mode"] = thinking_mode
        if reasoning_effort is not None:
            gen_kwargs["reasoning_effort"] = reasoning_effort

        rendered_texts: list[str] = []
        all_images: list[Image.Image] = []
        for conv in conversations:
            items, conv_images = _openai_messages_to_conversation_items(list(conv), tools=tools)
            templated = self._veomni_chat_template.apply_chat_template(
                items,
                thinking_mode=thinking_mode,
                reasoning_effort=reasoning_effort,
            )
            if add_generation_prompt:
                templated = self._veomni_chat_template.apply_generation_prompt(
                    templated,
                    generation_kwargs=gen_kwargs or None,
                )
            rendered_texts.append(_conversation_items_to_text(templated, self.image_token))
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
