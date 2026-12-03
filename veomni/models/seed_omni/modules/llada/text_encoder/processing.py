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

"""CPU worker for :class:`LladaTextEncoder`.

Tokenizing, chat-templating and the dLLM corruption all happen here, in a
DataLoader worker, before ``dyn_bsz`` measures the sample. The masked tensors
ride on the sample's ``ConversationItem`` so the GPU-side ``encode_pre`` only
has to pack them.
"""

from __future__ import annotations

from typing import Any

import torch

from ......data.chat_template import build_chat_template
from ......data.data_transform import process_conversation_example, process_llada_example
from ......models.auto import build_tokenizer
from ......utils.constants import IGNORE_INDEX
from ....utils.conversation import ConversationItem
from ...module_processing_base import ModulePreprocessorBase


class LladaTextEncoderPreprocessor(ModulePreprocessorBase):
    """Chat-template + dLLM masking for one LLaDA / LLaDA-MoE sample, on CPU.

    Holds the chat template and special-token ids only -- never the model --
    so it is picklable into workers.
    """

    def __init__(
        self,
        chat_template: Any,
        *,
        mask_token_id: int | None,
        max_seq_len: int,
        text_keys: str | list[str] = "messages",
        mask_eps: float = 1e-3,
        mask_seed: int = 0,
    ) -> None:
        self._chat_template = chat_template
        self._mask_token_id = mask_token_id
        self._max_seq_len = max_seq_len
        self._text_keys = text_keys
        self._mask_eps = mask_eps
        self._mask_seed = mask_seed

    @classmethod
    def from_pretrained(
        cls,
        module_path: str,
        *,
        config_overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LladaTextEncoderPreprocessor:
        """Build from the checkpoint subfolder alone, mirroring HF's ``from_pretrained``."""
        overrides = dict(config_overrides or {})
        del kwargs
        tokenizer = build_tokenizer(module_path)
        template_name = overrides.pop("chat_template", "llada")
        chat_template = build_chat_template(template_name, tokenizer)
        mask_token_id = overrides.pop("mask_token_id", None)
        if mask_token_id is None:
            from transformers import PretrainedConfig

            config_dict, _ = PretrainedConfig.get_config_dict(module_path)
            mask_token_id = config_dict.get("mask_token_id")
        worker = cls(
            chat_template,
            mask_token_id=mask_token_id,
            max_seq_len=int(overrides.pop("max_seq_len", 4096)),
            text_keys=overrides.pop("text_keys", "messages"),
            mask_eps=float(overrides.pop("mask_eps", 1e-3)),
            mask_seed=int(overrides.pop("mask_seed", 0)),
            **overrides,
        )
        # Held directly so `bind_module_assets` can reach it via `MODULE_ASSET_ATTRS`.
        worker._tokenizer = tokenizer
        return worker

    def preprocess_conversations(
        self, conversation_list: list[list[Any]], inference: bool = False, **kwargs: Any
    ) -> None:
        """Replace each sample's turn list with its masked token tensors."""
        mask_epoch = kwargs.get("mask_epoch", 0)
        for index, sample in enumerate(conversation_list):
            messages = [
                {"role": getattr(item, "role", "user"), "content": getattr(item, "value", "")}
                for item in sample
                if getattr(item, "type", None) == "text"
            ]
            if not messages:
                continue
            example = {"messages": messages}
            if inference:
                processed = self._encode_for_inference(example)
            else:
                (processed,) = process_llada_example(
                    example,
                    self._chat_template,
                    self._max_seq_len,
                    mask_token_id=self._mask_token_id,
                    text_keys=self._text_keys,
                    mask_eps=self._mask_eps,
                    mask_seed=self._mask_seed,
                    mask_epoch=mask_epoch,
                )
            item = ConversationItem(type="text", value=processed, role="assistant")
            item.meta["_omni_token_len"] = int(processed_len(processed))
            conversation_list[index] = [item]

    def _encode_for_inference(self, example: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Tokenize without corrupting, and open the assistant turn."""
        (tokenized,) = process_conversation_example(example, self._chat_template, self._max_seq_len, self._text_keys)
        input_ids = tokenized["input_ids"]
        labels = tokenized["labels"]
        tokenizer = self._chat_template.tokenizer
        header = tokenizer(_ASSISTANT_HEADER, add_special_tokens=False)["input_ids"]
        if header:
            input_ids = torch.cat([input_ids, torch.tensor(header, dtype=input_ids.dtype)])
        n = int(input_ids.numel())
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones(n, dtype=torch.long),
            "labels": torch.full((n,), IGNORE_INDEX, dtype=labels.dtype),
            "loss_weight": torch.zeros(n, dtype=torch.float32),
            "answer_mask": torch.zeros(n, dtype=torch.long),
        }


#: Llama-3 style turn opener, the same one ``LladaTemplate`` uses.
_ASSISTANT_HEADER = "<|start_header_id|>assistant<|end_header_id|>\n\n"


def processed_len(value: Any) -> int:
    """Physical token span of a processed sample value."""
    if isinstance(value, dict):
        ids = value.get("input_ids")
        if ids is not None:
            return int(ids.numel())
    return 0


__all__ = ["LladaTextEncoderPreprocessor", "_ASSISTANT_HEADER", "processed_len"]
