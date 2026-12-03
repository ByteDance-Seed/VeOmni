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

"""CPU worker for :class:`LladaVTextEncoder`.

Chat-templating, tokenizing, SigLIP tiling, and dLLM corruption all happen here
in a DataLoader worker before ``dyn_bsz`` measures the sample.
"""

from __future__ import annotations

from typing import Any

from ......data.chat_template import build_chat_template
from ......data.data_transform import process_llada_v_example
from ......models.auto import build_tokenizer
from ......utils.constants import IGNORE_INDEX
from ......utils.logging import get_logger
from ....utils.conversation import ConversationItem
from ...llada.text_encoder.processing import _ASSISTANT_HEADER, LladaTextEncoderPreprocessor, processed_len


logger = get_logger(__name__)


class LladaVTextEncoderPreprocessor(LladaTextEncoderPreprocessor):
    """LLaDA-V's CPU preprocessor: dense masking plus the image tower's inputs."""

    def __init__(
        self,
        chat_template: Any,
        *,
        mask_token_id: int | None,
        image_processor: Any,
        image_seq_len: int,
        max_seq_len: int,
        text_keys: str | list[str] = "messages",
        mask_eps: float = 1e-3,
        mask_seed: int = 0,
    ) -> None:
        super().__init__(
            chat_template,
            mask_token_id=mask_token_id,
            max_seq_len=max_seq_len,
            text_keys=text_keys,
            mask_eps=mask_eps,
            mask_seed=mask_seed,
        )
        self._image_processor = image_processor
        self._image_seq_len = image_seq_len

    @classmethod
    def from_pretrained(
        cls,
        module_path: str,
        *,
        config_overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LladaVTextEncoderPreprocessor:
        overrides = dict(config_overrides or {})
        del kwargs
        tokenizer = build_tokenizer(module_path)
        template_name = overrides.pop("chat_template", "llada")
        chat_template = build_chat_template(template_name, tokenizer)

        mask_token_id = overrides.pop("mask_token_id", None)
        image_seq_len = overrides.pop("image_seq_len", None)
        if mask_token_id is None or image_seq_len is None:
            from transformers import PretrainedConfig

            config_dict, _ = PretrainedConfig.get_config_dict(module_path)
            if mask_token_id is None:
                mask_token_id = config_dict.get("mask_token_id")
            if image_seq_len is None:
                if "image_seq_len" in config_dict:
                    image_seq_len = config_dict["image_seq_len"]
                else:
                    side = config_dict["vision_config"]["image_size"] // config_dict["vision_config"]["patch_size"]
                    image_seq_len = side * (side + 1)

        worker = cls(
            chat_template,
            mask_token_id=mask_token_id,
            image_processor=_load_image_processor(module_path),
            image_seq_len=int(image_seq_len),
            max_seq_len=int(overrides.pop("max_seq_len", 4096)),
            text_keys=overrides.pop("text_keys", "messages"),
            mask_eps=float(overrides.pop("mask_eps", 1e-3)),
            mask_seed=int(overrides.pop("mask_seed", 0)),
            **overrides,
        )
        worker._tokenizer = tokenizer
        return worker

    def preprocess_conversations(
        self, conversation_list: list[list[Any]], inference: bool = False, **kwargs: Any
    ) -> None:
        mask_epoch = kwargs.get("mask_epoch", 0)
        for index, sample in enumerate(conversation_list):
            messages: list[dict[str, Any]] = []
            images: list[Any] = []
            for item in sample:
                kind = getattr(item, "type", None)
                if kind == "image":
                    images.append(_to_pil(item.value))
                    if messages:
                        messages[-1]["content"] = f"<image>{messages[-1]['content']}"
                    else:
                        messages.append({"role": getattr(item, "role", "user"), "content": "<image>"})
                elif kind == "text":
                    role = getattr(item, "role", "user")
                    if messages and messages[-1]["content"] == "<image>":
                        messages[-1]["content"] = f"<image>{getattr(item, 'value', '')}"
                    else:
                        messages.append({"role": role, "content": getattr(item, "value", "")})
            if not messages:
                continue
            example = {"messages": messages, "images": images}
            if inference:
                (processed,) = self._encode_for_inference(example)
            else:
                (processed,) = process_llada_v_example(
                    example,
                    self._chat_template,
                    self._max_seq_len,
                    mask_token_id=self._mask_token_id,
                    image_processor=self._image_processor,
                    image_seq_len=self._image_seq_len,
                    text_keys=self._text_keys,
                    mask_eps=self._mask_eps,
                    mask_seed=self._mask_seed,
                    mask_epoch=mask_epoch,
                )
            item = ConversationItem(type="text", value=processed, role="assistant")
            item.meta["_omni_token_len"] = int(processed_len(processed))
            conversation_list[index] = [item]

    def _encode_for_inference(self, example: dict[str, Any]) -> list[dict[str, Any]]:
        import torch

        (sample,) = process_llada_v_example(
            example,
            self._chat_template,
            self._max_seq_len,
            mask_token_id=self._mask_token_id,
            image_processor=self._image_processor,
            image_seq_len=self._image_seq_len,
            text_keys=self._text_keys,
            mask_eps=self._mask_eps,
            image_key="images",
        )
        input_ids = sample["input_ids"]
        tokenizer = self._chat_template.tokenizer
        header = tokenizer(_ASSISTANT_HEADER, add_special_tokens=False)["input_ids"]
        if header:
            input_ids = torch.cat([input_ids, torch.tensor(header, dtype=input_ids.dtype)])
            for key in ("attention_mask", "image_mask"):
                pad = torch.zeros(len(header), dtype=sample[key].dtype)
                sample[key] = torch.cat([sample[key], pad])
            sample["labels"] = torch.cat([sample["labels"], torch.full((len(header),), IGNORE_INDEX)])
            sample["loss_weight"] = torch.cat([sample["loss_weight"], torch.zeros(len(header))])
        sample["input_ids"] = input_ids
        sample["labels"] = torch.full_like(sample["labels"], IGNORE_INDEX)
        sample["loss_weight"] = torch.zeros_like(sample["loss_weight"], dtype=torch.float32)
        sample["answer_mask"] = torch.zeros_like(sample["labels"], dtype=torch.long)
        return [sample]


def _to_pil(value: Any) -> Any:
    import torch
    from PIL import Image

    if isinstance(value, torch.Tensor):
        return Image.fromarray(value.permute(1, 2, 0).contiguous().cpu().numpy())
    return value


def _load_image_processor(module_path: str) -> Any:
    from transformers import AutoImageProcessor

    return AutoImageProcessor.from_pretrained(module_path)


__all__ = ["LladaVTextEncoderPreprocessor"]
