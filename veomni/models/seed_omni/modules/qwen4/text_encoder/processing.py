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

"""Worker-side preprocessor and tokenizer loader for :class:`Qwen4TextEncoder`."""

from __future__ import annotations

import os
from typing import Any

from transformers import AutoTokenizer

from veomni.utils import logging

from .....auto import build_tokenizer
from ...text_encoder.chat_template import TextEncoderChatTemplate
from ...text_encoder.processing import TextEncoderPreprocessor
from .chat_template import Qwen4ChatTemplate


logger = logging.get_logger(__name__)


def build_qwen4_tokenizer(module_path: str) -> Any:
    """Load the Qwen4 tokenizer, falling back to ``tokenizer-compat/`` if remote code lacks optional deps."""
    try:
        return build_tokenizer(module_path)
    except ImportError as err:
        compat_dir = os.path.join(module_path, "tokenizer-compat")
        if os.path.isdir(compat_dir):
            logger.warning_rank0(
                f"qwen4_text_encoder: remote tokenizer load at '{module_path}' failed ({err}); "
                f"falling back to '{compat_dir}'."
            )
            return AutoTokenizer.from_pretrained(compat_dir, trust_remote_code=False)
        raise


class Qwen4TextEncoderPreprocessor(TextEncoderPreprocessor):
    """Qwen4 ChatML chat template + tokenize worker."""

    def __init__(
        self,
        chat_template: TextEncoderChatTemplate,
        *,
        spatial_merge_size: int = 2,
        **kwargs: Any,
    ) -> None:
        super().__init__(chat_template)
        del kwargs
        self._spatial_merge_size = int(spatial_merge_size)

    @classmethod
    def build_chat_template(
        cls,
        module_path: str,
        *,
        config_overrides: dict[str, Any] | None = None,
    ) -> TextEncoderChatTemplate:
        overrides = config_overrides or {}
        template = Qwen4ChatTemplate(build_qwen4_tokenizer(module_path))
        template.spatial_merge_size = int(overrides.get("spatial_merge_size", 2))
        return template


__all__ = ["Qwen4TextEncoderPreprocessor", "build_qwen4_tokenizer"]
