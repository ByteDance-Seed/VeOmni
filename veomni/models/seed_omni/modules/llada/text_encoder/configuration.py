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

"""Config for :class:`LladaTextEncoder`."""

from __future__ import annotations

from ...text_encoder.configuration import TextEncoderConfig


class LladaTextEncoderConfig(TextEncoderConfig):
    """Word-token embedding + LM head config for LLaDA / LLaDA-MoE mask predictors.

    Shared by dense LLaDA and LLaDA-MoE: the vocabulary half is MoE-agnostic.
    """

    model_type = "llada_text_encoder"

    def __init__(
        self,
        mask_token_id: int = 126336,
        mask_eps: float = 1e-3,
        mask_seed: int = 0,
        chat_template: str = "llada",
        **kwargs,
    ):
        self.mask_token_id = int(mask_token_id)
        self.mask_eps = float(mask_eps)
        self.mask_seed = int(mask_seed)
        self.chat_template = str(chat_template)
        super().__init__(**kwargs)


__all__ = ["LladaTextEncoderConfig"]
