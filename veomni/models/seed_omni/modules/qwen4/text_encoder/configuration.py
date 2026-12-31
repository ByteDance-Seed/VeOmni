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

"""Config for :class:`Qwen4TextEncoder`."""

from __future__ import annotations

from typing import Any

from ...text_encoder.configuration import TextEncoderConfig


class Qwen4TextEncoderConfig(TextEncoderConfig):
    """Token embedding + untied LM head config for Qwen4."""

    model_type = "qwen4_text_encoder"

    def __init__(
        self,
        vocab_size: int = 248320,
        hidden_size: int = 2048,
        tie_word_embeddings: bool = False,
        lm_head_bias: bool = False,
        freeze: bool = False,
        mtp_loss_weight: float = 0.1,
        **kwargs: Any,
    ):
        self.freeze = freeze
        self.mtp_loss_weight = float(mtp_loss_weight)
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            tie_word_embeddings=tie_word_embeddings,
            lm_head_bias=lm_head_bias,
            **kwargs,
        )
