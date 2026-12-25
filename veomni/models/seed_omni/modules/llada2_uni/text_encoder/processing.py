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

"""Asset binder for :class:`LladaUniTextEncoder`.

Because ``LladaUniTextEncoder`` splices per-image VQ token ids produced by the
sibling ``llada2_uni_image_tokenizer``'s GPU ``encode`` forward, tokenization
and dLLM masking happen inside ``encode_pre`` after ``image_tokenizer.encode``
has run. This preprocessor therefore binds the HuggingFace tokenizer onto the
module (via ``bind_module_assets``) and performs no worker-side mutation on
``conversation_list``.
"""

from __future__ import annotations

from typing import Any

import torch

from .....auto import build_tokenizer
from ....utils.conversation import _OMNI_TOKEN_LEN
from ...module_processing_base import ModulePreprocessorBase
from .chat_template import LladaUniChatMarkers, apply_lladauni_chat_template


class LladaUniTextEncoderPreprocessor(ModulePreprocessorBase):
    """Tokenizer asset binder and CPU length estimator for :class:`LladaUniTextEncoder`."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._markers = LladaUniChatMarkers()

    @classmethod
    def from_pretrained(
        cls,
        module_path: str,
        *,
        config_overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LladaUniTextEncoderPreprocessor:
        del config_overrides, kwargs
        return cls(build_tokenizer(module_path))

    def preprocess_conversations(
        self,
        conversation_list: list[list[Any]],
        inference: bool = False,
        **kwargs: Any,
    ) -> None:
        del inference, kwargs
        if self._tokenizer is None:
            return
        for sample in conversation_list:
            text_items = [it for it in sample if getattr(it, "type", None) == "text"]
            if not text_items:
                continue
            if all(isinstance(getattr(it, "value", None), torch.Tensor) for it in text_items):
                for it in text_items:
                    it.meta.setdefault(_OMNI_TOKEN_LEN, 0 if getattr(it, "is_dummy", False) else int(it.value.numel()))
                continue
            # Estimate templated text tokens per supervision status without mutating raw text values
            # (GPU encode_pre splices VQ ids and applies the template + dLLM masking).
            templated = apply_lladauni_chat_template(sample, self._markers)
            supervised_text_tokens = 0
            nonsupervised_text_tokens = 0
            for part in templated:
                if part.is_dummy or part.type != "text":
                    continue
                n_toks = len(self._tokenizer(str(part.value), add_special_tokens=False)["input_ids"])
                if part.meta.get("loss_mask"):
                    supervised_text_tokens += n_toks
                else:
                    nonsupervised_text_tokens += n_toks

            real_assistant = [it for it in text_items if not getattr(it, "is_dummy", False) and it.role == "assistant"]
            real_other = [it for it in text_items if not getattr(it, "is_dummy", False) and it.role != "assistant"]
            for it in text_items:
                it.meta[_OMNI_TOKEN_LEN] = 0
            if real_assistant and real_other:
                real_other[0].meta[_OMNI_TOKEN_LEN] = int(nonsupervised_text_tokens)
                real_assistant[0].meta[_OMNI_TOKEN_LEN] = int(supervised_text_tokens)
            elif real_assistant:
                real_assistant[0].meta[_OMNI_TOKEN_LEN] = int(nonsupervised_text_tokens + supervised_text_tokens)
            elif real_other:
                real_other[0].meta[_OMNI_TOKEN_LEN] = int(nonsupervised_text_tokens + supervised_text_tokens)

    def __call__(self, batch: dict[str, Any], inference: bool = False, **kwargs: Any) -> None:
        self.preprocess_conversations(batch["conversation_list"], inference=inference, **kwargs)


__all__ = ["LladaUniTextEncoderPreprocessor"]
